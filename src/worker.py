import torch
import torch.distributed as dist
import numpy as np
import pickle
import os
import time
import socket
import struct

def init_dist():
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    print(f"Rank {rank} initialized with world_size {world_size}")
    return rank, world_size

def to_binary(num, bits):
    if num < 0:
        num = (1 << bits) + num
        
    bits_array = np.array([(num >> i) & 1 for i in range(bits)], dtype=np.uint8)
    return bits_array

def send_bits(bits, dst):
    tensor = torch.tensor(bits, dtype=torch.uint8)
    dist.send(tensor, dst=dst)

def recv_bits(src, bits):
    tensor = torch.zeros(bits, dtype=torch.uint8)
    dist.recv(tensor, src=src)
    return tensor.numpy()

def share_bits_from_party(value, bits, src, rank, other_rank):
    if rank == src:
        my_bits = to_binary(value, bits)
        my_share = np.random.randint(0, 2, bits, dtype=np.uint8)
        other_share = my_bits ^ my_share
        send_bits(other_share, other_rank)
        return my_share
    else:
        my_share = recv_bits(src, bits)
        return my_share

def xor_op(x_share, y_share):
    return x_share ^ y_share

def not_op(x_shares, rank):
    if rank == 0:
        return 1 ^ x_shares
    else:
        return x_shares 

def beaver_and_bit(x_share, y_share, triple, rank):
    a_share, b_share, c_share = triple
    
    # Локально вычисляем доли d_i = x_i ^ a_i и e_i = y_i ^ b_i
    d_i = xor_op(x_share, a_share)
    e_i = xor_op(y_share, b_share)

    # Восстанавливаем d и e (публичные значения)
    d_tensor = torch.tensor([d_i], dtype=torch.uint8)
    e_tensor = torch.tensor([e_i], dtype=torch.uint8)
    
    dist.all_reduce(d_tensor, op=dist.ReduceOp.SUM) 
    dist.all_reduce(e_tensor, op=dist.ReduceOp.SUM)
    
    d = d_tensor.item() % 2
    e = e_tensor.item() % 2

    # Вычисляем долю результата z_i: z_i = c_i ^ (d & b_i) ^ (e & a_i)
    z = c_share ^ (d & b_share) ^ (e & a_share)
    
    # Только rank 0 добавляет публичный терм (d & e)
    if rank == 0:
        z = z ^ (d & e)
    
    return z % 2

class BeaverPool:
    
    def __init__(self, rank):
        self.rank = rank
        self.sock = None
        self.connect_to_ttp()

    def connect_to_ttp(self):
        host = os.getenv('TTP_HOST', 'localhost')
        port = int(os.getenv('TTP_PORT', 8765))
        
        print(f"[Rank {self.rank}] Connecting to TTP at {host}:{port}...")
        
        for i in range(10):
            try:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.connect((host, port))

                self.sock.sendall(str(self.rank).encode())
                print(f"[Rank {self.rank}] Connected to TTP.")
                return # Успех
            except ConnectionRefusedError:
                print(f"[Rank {self.rank}] TTP not ready. Retrying... ({i+1}/10)")
                time.sleep(2)
            except Exception as e:
                print(f"[Rank {self.rank}] Error connecting to TTP: {e}")
                self.close()
                raise
        
        raise ConnectionError(f"[Rank {self.rank}] Could not connect to TTP after 10 attempts.")

    def next_triple(self):
        try:
            self.sock.sendall(b'GET')

            header = self.sock.recv(4)
            if not header:
                raise ConnectionError("TTP closed connection while waiting for header.")
            
            data_len = struct.unpack('!L', header)[0]

            data = b''
            while len(data) < data_len:
                chunk = self.sock.recv(data_len - len(data))
                if not chunk:
                    raise ConnectionError("TTP closed connection while receiving data.")
                data += chunk

            triple = pickle.loads(data)
            return triple

        except Exception as e:
            print(f"[Rank {self.rank}] Error in next_triple: {e}")
            self.close()
            raise

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None

def add_op(x_shares, y_shares, pool, rank, bits):
    result = np.zeros(bits, dtype=np.uint8)
    
    c_share = np.uint8(0) 
    
    for i in range(bits):
        result[i] = xor_op(xor_op(x_shares[i], y_shares[i]), c_share)
        
        and_xy = beaver_and_bit(x_shares[i], y_shares[i], pool.next_triple(), rank)
        and_xc = beaver_and_bit(x_shares[i], c_share, pool.next_triple(), rank)
        and_yc = beaver_and_bit(y_shares[i], c_share, pool.next_triple(), rank)
        
        c_share = xor_op(and_xy, xor_op(and_xc, and_yc))
        
    return result

def subtract_op(a_shares, b_shares, pool, rank, bits):    
    # Вычисляем (NOT b)
    not_b_shares = not_op(b_shares, rank)
    
    # Вычисляем a + (NOT b)
    diff_shares = add_op(a_shares, not_b_shares, pool, rank, bits)
    
    # Готовим доли для числа 1 (1 = [1]_A + [0]_B)
    one_bits = np.zeros(bits, dtype=np.uint8)
    one_bits[0] = 1 # 1 в LSB

    one_shares = one_bits if rank == 0 else np.zeros(bits, dtype=np.uint8)
    
    # Вычисляем (a + NOT b) + 1
    final_diff_shares = add_op(diff_shares, one_shares, pool, rank, bits)
    return final_diff_shares

def reconstruct_bits_to_int(shares_list, bits):
    recon_bits = []
    for bit_share in shares_list:
        s_tensor = torch.tensor([bit_share], dtype=torch.uint8)
        dist.all_reduce(s_tensor, op=dist.ReduceOp.SUM)
        s_bit = int((s_tensor % 2).item())
        recon_bits.append(s_bit)
        
    val = 0
    for i in range(bits):
        if recon_bits[i] == 1:
            val = val | (1 << i)
            
    msb = recon_bits[bits - 1]
    if msb == 1: 
        val = val - (1 << bits)
        
    return val

def read_input_data(rank):
    input_file_path = os.environ.get('INPUT_FILE_PATH')
    
    if not input_file_path:
        raise EnvironmentError(f"[Rank {rank}] Переменная INPUT_FILE_PATH не установлена.")
    
    try:
        with open(input_file_path, 'r') as f:
            number = int(f.read().strip())
        return number
    except Exception as e:
        print(f"[Rank {rank}] Критическая ошибка при чтении файла {input_file_path}: {e}")
        raise

if __name__ == "__main__":
    rank, world_size = init_dist()
    other_rank = 1 - rank
    bits = 32

    dist.barrier() 

    np.random.seed(42 + rank)

    my_input_val = read_input_data(rank)

    a_input = my_input_val if rank == 0 else 0
    b_input = my_input_val if rank == 1 else 0
    
    pool = None
    try:
        pool = BeaverPool(rank)
        dist.barrier() 
    except Exception as e:
        dist.destroy_process_group()
        exit(1)
    
    a_shares = share_bits_from_party(a_input, bits, src=0, rank=rank, other_rank=other_rank)
    b_shares = share_bits_from_party(b_input, bits, src=1, rank=rank, other_rank=other_rank)

    print(f"\n--- Rank {rank} starting comparison (a < b) ---")
    start_time = time.time()

    diff_shares = subtract_op(a_shares, b_shares, pool, rank, bits)
    
    end_time = time.time()
    print(f"--- Rank {rank} finished computation in {end_time - start_time:.4f}s ---")

    msb_share = diff_shares[bits - 1]
    msb_tensor = torch.tensor([msb_share], dtype=torch.uint8)
    
    dist.all_reduce(msb_tensor, op=dist.ReduceOp.SUM)
    sign = int((msb_tensor % 2).item())
    
    dist.barrier()

    if rank == 0:
        a_val = my_input_val
        b_val = "SECRET"
        
        result_a_lt_b = (sign == 1) 
        
        print("\n" + "="*35)
        print("SECURE COMPARISON RESULT")
        print(f"INPUTS: a = {a_val}, b = {b_val} (unknown for rank 0)")
        print(f"RESULT: Is a < b?  ->  {result_a_lt_b}")
        print("="*35 + "\n")

    dist.barrier()
    a_recon = reconstruct_bits_to_int(a_shares, bits)
    dist.barrier()
    b_recon = reconstruct_bits_to_int(b_shares, bits)
    dist.barrier()
    diff_recon = reconstruct_bits_to_int(diff_shares, bits)

    if rank == 0:
        b_val_tensor = torch.tensor([0], dtype=torch.int)
        dist.recv(b_val_tensor, src=1)
        b_actual = b_val_tensor.item()
        
        print("\n--- VERIFICATION (Rank 0 - Debug Only) ---")
        print(f"Reconstructed a = {a_recon} (Expected: {my_input_val})")
        print(f"Reconstructed b = {b_recon} (Expected: {b_actual})")
        print(f"Reconstructed diff (a - b) = {diff_recon} (Expected: {my_input_val - b_actual})")
        print("------------------------------------------")

    elif rank == 1:
        b_val_tensor = torch.tensor([my_input_val], dtype=torch.int)
        dist.send(b_val_tensor, dst=0)
    
    dist.barrier()
    pool.close()
    dist.destroy_process_group()