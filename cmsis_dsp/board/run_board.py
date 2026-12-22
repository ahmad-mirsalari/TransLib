#!/usr/bin/env python3
"""Run the comparison firmware on the NUCLEO-N657X0-Q (Linux or macOS).

For each ELF: start ST-LINK_gdbserver, load the firmware into RAM with GDB (the
same method as the STM32CubeIDE debug button), run it, read the UART until
"#END", and collect the CSV rows. Standard library only.

The board must be in development boot mode: BOOT1 in position 2-3.
Tools are searched in PATH and in the usual STM32CubeIDE / STM32CubeCLT folders;
override with the variables STLINK_GDBSERVER, CUBEPROG_BIN and GDB.
"""
import argparse
import glob
import os
import select
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import termios
import time

HOME = os.path.expanduser("~")
ROOTS = ["/opt/st/stm32cubeide_*", "/opt/ST/STM32CubeCLT*", "/opt/st/stm32cubeclt_*",
         HOME + "/st/stm32cubeide_*", HOME + "/STM32CubeIDE*", HOME + "/st/stm32cubeclt_*",
         "/Applications/STM32CubeIDE.app/Contents/Eclipse",
         "/usr/local/STMicroelectronics/STM32Cube", HOME + "/STMicroelectronics/STM32Cube"]
LOADER = "MX25UM51245G_STM32N6570-NUCLEO.stldr"


def find(name, variable, subfolders):
    if os.environ.get(variable):
        return os.environ[variable]
    hits = [p for r in ROOTS for s in subfolders for p in glob.glob(f"{r}/{s}/{name}")]
    hits = [p for p in hits if os.access(p, os.X_OK)]
    found = max(hits, key=os.path.getmtime) if hits else shutil.which(name)
    if not found:
        sys.exit(f"{name} not found. Set {variable} to its full path.")
    return found


def cubeprogrammer_folder():
    if os.environ.get("CUBEPROG_BIN"):
        return os.environ["CUBEPROG_BIN"]
    return os.path.dirname(find("STM32_Programmer_CLI", "CUBEPROG_CLI", [
        "plugins/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.*/tools/bin",
        "STM32CubeProgrammer/bin"]))


def serial_port(requested):
    if requested:
        return requested
    ports = sorted(glob.glob("/dev/serial/by-id/*STLINK*") or glob.glob("/dev/serial/by-id/*ST-LINK*")
                   or glob.glob("/dev/ttyACM*") or glob.glob("/dev/cu.usbmodem*"))
    if len(ports) != 1:
        sys.exit(f"Found {len(ports)} possible serial ports {ports}. Choose one with PORT=/dev/...")
    return ports[0]


def open_uart(path):
    """115200 baud, 7 data bits + odd parity, 1 stop bit (as in the projects)."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except PermissionError:
        sys.exit(f"No permission for {path}. Run: sudo usermod -aG dialout $USER, then log in again.")
    except OSError as e:
        sys.exit(f"Cannot open {path}: {e}")
    a = termios.tcgetattr(fd)
    a[0] = a[1] = a[3] = 0                                        # raw
    a[2] = termios.CS7 | termios.PARENB | termios.PARODD | termios.CREAD | termios.CLOCAL
    a[4] = a[5] = termios.B115200
    try:
        termios.tcsetattr(fd, termios.TCSANOW, a)
    except termios.error as e:  # drivers may reject parity; bit 7 is masked anyway
        print(f"Warning: serial settings not fully applied: {e}", file=sys.stderr)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stop(process):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def tail(log):
    log.flush()
    log.seek(0)
    return "".join(log.readlines()[-15:])


def run(elf, args, server, gdb, prog):
    """Return the UART lines between #BEGIN and #END."""
    port = free_port()
    uart = open_uart(args.port)
    srv = dbg = None
    with tempfile.TemporaryFile("w+") as slog, tempfile.TemporaryFile("w+") as glog:
        try:
            # SWD, access port 1, connect under reset: values of the .launch file
            srv = subprocess.Popen([server, "-d", "-m", "1", "-k", "-p", str(port), "-cp", prog],
                                   stdout=slog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            # A TCP probe would use up the server's only client, so watch its log.
            # If the message is missing (buffered output), go on after 10 s anyway.
            deadline = time.time() + 10
            while "Waiting for debugger" not in tail(slog) and time.time() < deadline:
                if srv.poll() is not None:
                    raise RuntimeError("ST-LINK_gdbserver stopped. Check the USB cable, BOOT1 = 2-3,"
                                       " and that no debug session is open.\n" + tail(slog))
                time.sleep(0.2)
            dbg = subprocess.Popen(
                [gdb, "-q", "-nx", "-batch", "-ex", "set confirm off", "-ex", "set pagination off",
                 "-ex", "set remotetimeout 20", "-ex", f"target remote localhost:{port}",
                 "-ex", "load", "-ex", "continue", elf],
                stdout=glog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

            lines, text, active = [], b"", False
            deadline = time.time() + args.timeout
            while time.time() < deadline:
                if select.select([uart], [], [], 0.5)[0]:
                    try:
                        text += os.read(uart, 4096)
                    except BlockingIOError:
                        continue
                    *full, text = text.split(b"\n")
                    for raw in full:
                        line = bytes(b & 0x7F for b in raw).decode("ascii").strip()
                        if line == "#BEGIN":
                            lines, active = [], True
                        elif line == "#END" and active:
                            return lines
                        elif active and line:
                            print("  " + line, flush=True)
                            lines.append(line)
                elif dbg.poll() is not None:
                    raise RuntimeError("GDB stopped before the benchmark finished.\n" + tail(glog))
            raise RuntimeError(f"No #END after {args.timeout} s. Check PORT and BOOT1.\n" + tail(glog))
        finally:
            stop(dbg)
            stop(srv)
            os.close(uart)


def flash(args):
    prog = cubeprogrammer_folder()
    signed = os.path.splitext(args.flash)[0] + "-trusted.bin"
    if os.path.exists(signed):
        os.remove(signed)
    subprocess.run([f"{prog}/STM32_SigningTool_CLI", "-bin", args.flash, "-nk", "-of", "0x80000000", "-t", "fsbl",
                    "-o", signed, "-hv", "2.3", "-dump", signed, *shlex.split(args.sign_flags)], check=True)
    subprocess.run([f"{prog}/STM32_Programmer_CLI", "-c", "port=SWD", "mode=UR", "-el",
                    f"{prog}/ExternalLoader/{LOADER}", "-w", signed, "0x70000000", "-v"], check=True)
    print("Done. Set BOOT0 and BOOT1 to position 1-2 and press reset.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("elf", nargs="*")
    p.add_argument("--port")
    p.add_argument("--csv")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--flash")
    p.add_argument("--sign-flags", default="")
    args = p.parse_args()
    if args.flash:
        try:
            return flash(args)
        except (OSError, subprocess.CalledProcessError) as e:
            sys.exit(f"Flashing failed: {e}")

    server = find("ST-LINK_gdbserver", "STLINK_GDBSERVER", [
        "plugins/com.st.stm32cube.ide.mcu.externaltools.stlink-gdb-server.*/tools/bin", "STLink-gdb-server/bin"])
    gdb = os.environ.get("GDB") or shutil.which("arm-none-eabi-gdb") or shutil.which("gdb-multiarch") or find(
        "arm-none-eabi-gdb", "GDB", ["plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.*/tools/bin",
                                     "GNU-tools-for-STM32/bin"])
    prog = cubeprogrammer_folder()
    args.port = serial_port(args.port)

    header, clock, rows, failed = None, None, [], []
    for elf in args.elf:
        print(f"== {os.path.basename(elf)}", flush=True)
        try:
            lines = run(elf, args, server, gdb, prog)
        except RuntimeError as e:
            print(f"FAILED: {e}", file=sys.stderr)
            failed.append(elf)
            continue
        if any("ERROR" in line for line in lines):
            failed.append(elf)
        for line in lines:
            if line.startswith("kernel,"):
                header = line
            elif line.startswith("# CPU"):
                clock = line
            elif not line.startswith("#"):
                rows.append(line)
    if args.csv and rows:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        if os.path.exists(args.csv):  # keep earlier results of the other kernels
            new = {r.split(",")[0] for r in rows}
            with open(args.csv) as f:
                old = [r for r in f.read().splitlines() if r and not r.startswith(("#", "kernel,"))]
            rows = [r for r in old if r.split(",")[0] not in new] + rows
        with open(args.csv, "w") as f:
            f.write("\n".join(["# NUCLEO-N657X0-Q", clock or "#", header or "#", *rows]) + "\n")
        print(f"Saved {len(rows)} rows in {args.csv}")
    if failed:
        sys.exit("Failed: " + " ".join(os.path.basename(e) for e in failed))


if __name__ == "__main__":
    main()
