import asyncio
import numpy as np
import pickle
import struct
import time

clients = {}
requests_pending = {0: False, 1: False}
triple_counter = 0

def generate_beaver_triple_shares():
    # Генерируем случайные биты a и b
    a = np.random.randint(0, 2, dtype=np.uint8)
    b = np.random.randint(0, 2, dtype=np.uint8)
    # Вычисляем c = a & b
    c = a & b

    # Генерируем случайные доли для Rank 0
    a0 = np.random.randint(0, 2, dtype=np.uint8)
    b0 = np.random.randint(0, 2, dtype=np.uint8)
    c0 = np.random.randint(0, 2, dtype=np.uint8)

    # Вычисляем доли для Rank 1
    a1 = a ^ a0
    b1 = b ^ b0
    c1 = c ^ c0

    shares0 = (a0, b0, c0)
    shares1 = (a1, b1, c1)
    
    return shares0, shares1

async def send_data(writer, data):
    payload = pickle.dumps(data)
    header = struct.pack('!L', len(payload)) 
    
    writer.write(header + payload)
    await writer.drain()

async def handle_client(reader, writer):    
    try:
        rank_data = await asyncio.wait_for(reader.read(100), timeout=5.0)
        rank = int(rank_data.decode().strip())
    except Exception:
        print("[TTP ERROR] Connection closed before rank received.")
        writer.close()
        await writer.wait_closed()
        return

    if rank not in [0, 1]:
        print(f"[TTP ERROR] Invalid rank {rank} connected. Closing.")
        writer.close()
        await writer.wait_closed()
        return

    clients[rank] = writer
    addr = writer.get_extra_info('peername')
    print(f"[TTP] Client Rank {rank} connected from {addr}")

    try:
        while True:
            request = await reader.read(100)
            if not request or request.decode().strip() != 'GET':
                break

            requests_pending[rank] = True

            if requests_pending[0] and requests_pending[1]:
                
                shares0, shares1 = generate_beaver_triple_shares()

                await send_data(clients[0], shares0)
                await send_data(clients[1], shares1)
                
                global triple_counter
                triple_counter += 1

                requests_pending[0] = False
                requests_pending[1] = False

    except asyncio.CancelledError:
        print(f"[TTP] Connection to Rank {rank} cancelled.")
    except Exception as e:
        print(f"[TTP ERROR] Rank {rank}: {e}")
    finally:
        print(f"[TTP] Client Rank {rank} disconnected.")
        if rank in clients:
            del clients[rank]
            requests_pending[rank] = False

async def main():
    HOST = '0.0.0.0' # Слушаем на всех интерфейсах
    PORT = 8765
    
    server = await asyncio.start_server(handle_client, HOST, PORT)
    start_time = time.time()
    print(f"[TTP] Server started on {HOST}:{PORT}")
    
    try:
        async with server:
            await server.serve_forever()
    except asyncio.CancelledError:
        pass # Игнорируем отмену при остановке
    finally:
        end_time = time.time()
        print(f"\n[TTP] Server stopped. Total triples served: {triple_counter} in {end_time - start_time:.2f}s.")

if __name__ == "__main__":
    try:
        # Установка генератора случайных чисел для воспроизводимости (опционально)
        np.random.seed(42) 
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[TTP] Server interrupted by user.")