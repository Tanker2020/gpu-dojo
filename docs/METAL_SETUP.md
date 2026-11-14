# Metal setup (Apple Silicon Mac)

The Metal track runs only on macOS with Apple Silicon. The project compiles the
learner's `.metal` source at run time with Metal itself, so full Xcode is not
needed: the Xcode **Command Line Tools** are enough.

## 1. Copy the project to the Mac

Copy the whole `gpu-dojo` folder (for example to `~/gpu-dojo`). No internet
connection is needed, and nothing must be installed with `pip`.

If the project is in your private GitHub repository, cloning is an alternative:

```sh
git clone <your repo URL> gpu-dojo
```

A clone has no `workspace/` (your saved code and progress); copying the folder
keeps that directory.

## 2. Install the command line tools

Open **Terminal** and run:

```sh
xcode-select --install
```

Accept the dialog. The command line tools installer accepts its own license.
`sudo xcodebuild -license accept` applies only if you have full Xcode installed;
it fails with "requires Xcode" when only the command line tools are present.

Check that the tools and a Metal device are visible:

```sh
xcrun --sdk macosx --find clang++
system_profiler -json SPDisplaysDataType | grep -E "sppci_model|Metal"
```

Full Xcode is optional. The offline `metal` compiler is not required; it only
appears as an extra detail in `doctor`.

## 3. Check Python

The app needs **Python 3.9 or newer** and uses only the standard library.
macOS's command line tools usually provide Python 3.9:

```sh
python3 --version
```

If it is older than 3.9, install Python 3.12 from
<https://www.python.org/downloads/macos/> and use `python3` from that
installation.

## 4. Run the doctor

From the project folder:

```sh
python3 pz.py doctor
```

The **Metal (MSL)** section should say `CAN RUN` and list the macOS version,
chip, `xcrun`, `clang++`, the offline compiler (optional) and the device. Then
compile and run one tiny kernel end to end:

```sh
python3 pz.py doctor --metal-selftest
```

This must print a step for the device, compile, pipeline and run, ending in
`OK run` and exit 0.

## 5. Verify puzzle M01

```sh
python3 pz.py verify --track metal
```

The reference solution must be solved and the starter must not be. The first
run also measures the reference solution on this Mac and stores its timings in
`build/ref_perf_metal.json`.

## 6. Start the app

```sh
python3 pz.py serve
```

Open <http://127.0.0.1:8000>, choose **Metal** in the top bar and open
**M01 Map**. Write the kernel and press **Run**. The first check compiles the
`.metal` file and reports compile errors with your own line numbers.

## If something fails

Paste back:

1. `python3 pz.py doctor` output.
2. `python3 pz.py doctor --metal-selftest` output.
3. `python3 pz.py verify --track metal` output, if it started.
4. `sw_vers` (`ProductVersion`) and `sysctl -n machdep.cpu.brand_string`.

The doctor output names every tool it found and the exact reason for anything
missing, so it is enough to diagnose most setup problems without guessing.
