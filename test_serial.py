"""Quick test: send one command to COM8 and print any response."""
import time
try:
    import serial
    print("pyserial OK")
except ImportError:
    print("ERROR: pyserial not installed! Run: pip install pyserial")
    exit(1)

PORT = "COM8"
BAUD = 115200

print(f"Opening {PORT} @ {BAUD}...")
ser = serial.Serial(PORT, BAUD, timeout=1)
print(f"  is_open: {ser.is_open}")
print(f"  DTR: {ser.dtr}")

print("Waiting 2s for board reset...")
time.sleep(2)
ser.reset_input_buffer()

# Send a simple position command
test_msg = "0.0,0.0,0.01,0.0,0.0\r\n"
print(f"Sending: {test_msg.strip()}")
written = ser.write(test_msg.encode())
ser.flush()
print(f"  Bytes written: {written}")

# Wait and read any response
time.sleep(1)
if ser.in_waiting:
    resp = ser.read(ser.in_waiting).decode(errors="replace")
    print(f"  Response: {resp.strip()}")
else:
    print("  No response from board (may be normal if firmware doesn't echo)")

# Try gripper
test_msg2 = "GO\r\n"
print(f"Sending: {test_msg2.strip()}")
written = ser.write(test_msg2.encode())
ser.flush()
print(f"  Bytes written: {written}")

time.sleep(1)
if ser.in_waiting:
    resp = ser.read(ser.in_waiting).decode(errors="replace")
    print(f"  Response: {resp.strip()}")
else:
    print("  No response from board")

ser.close()
print("Done.")
