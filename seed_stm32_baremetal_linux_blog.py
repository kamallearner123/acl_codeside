"""
Seed script for the "Bare Metal C Programming STM32 on Linux: End-to-End Development Flow" blog post.

Author: Kamal Kumar Mukiri
Company: Apt Computing Labs
Idempotent: safely creates or updates the Post by slug.

Usage:
    python seed_stm32_baremetal_linux_blog.py
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "leetcode_clone.settings")

import django
django.setup()

from django.utils import timezone
from blogs.models import Post


SLUG = "bare-metal-c-programming-stm32-linux"
TITLE = "Bare Metal C Programming STM32 on Linux: End-to-End Development Flow"
AUTHOR = "Kamal Kumar Mukiri"
EXCERPT = (
    "Develop, compile, link, flash, and debug STM32 bare-metal C firmware entirely from Ubuntu Linux "
    "on the NUCLEO-L476RG without STM32 HAL or STM32CubeIDE—using ARM GCC, GNU Make, startup assembly, "
    "linker scripts, OpenOCD, ST-LINK, and GDB."
)
COVER_IMAGE = "/static/blogs/stm32-baremetal-linux/stm32-baremetal-linux-cover.svg"

CODE_PRE_STYLE = (
    "background-color: #0f172a; color: #e2e8f0; padding: 1.15rem 1.25rem; "
    "border-radius: 0.85rem; overflow-x: auto; font-size: 0.9rem; "
    "line-height: 1.65; border: 1px solid #1e293b; margin: 1.25rem 0 1.5rem;"
)
CODE_INNER_STYLE = "background: transparent; color: #e2e8f0; padding: 0; font-family: 'JetBrains Mono', Consolas, Monaco, monospace;"


def code_block(label: str, code: str) -> str:
    return (
        f'<div class="my-5 rounded-2xl overflow-hidden border border-slate-800 shadow-lg">'
        f'<div style="background:#1e293b; color:#94a3b8; padding:0.45rem 1rem; font-family:monospace; '
        f'font-size:0.78rem; font-weight:700; letter-spacing:0.04em; display:flex; justify-content:space-between; align-items:center;">'
        f'<span>{label}</span><span style="color:#FF5B5B;">Linux / STM32L476RG</span></div>'
        f'<pre style="{CODE_PRE_STYLE} margin:0; border:none; border-radius:0;"><code style="{CODE_INNER_STYLE}">{code}</code></pre>'
        f'</div>'
    )


HTML_CONTENT = f"""
<p class="lead" style="font-size: 1.2rem; font-weight: 500; color: #1E3557; line-height: 1.8;">
    You can develop, compile, link, flash, and debug STM32 firmware entirely from <strong>Ubuntu Linux</strong>—without relying on <strong>STM32 HAL</strong> or <strong>STM32CubeIDE</strong>. Working directly at the register and toolchain level gives you complete transparency into how C code becomes machine instructions running on an ARM Cortex-M microcontroller.
</p>

<p>
    In this end-to-end engineering guide, we use the <strong>STM32 NUCLEO-L476RG</strong> (ARM Cortex-M4 with FPU) as our target hardware and walk through the entire open-source Linux bare-metal stack:
</p>

<div class="grid sm:grid-cols-2 lg:grid-cols-4 gap-3 my-6">
    <div class="p-4 rounded-xl bg-brand-light border border-gray-200">
        <p class="font-bold text-brand-navy text-sm mb-1"><i class="fas fa-cogs text-brand-coral mr-1.5"></i> ARM GCC</p>
        <p class="text-xs text-brand-textSecondary mb-0">Cross-compiler (<code>arm-none-eabi-gcc</code>)</p>
    </div>
    <div class="p-4 rounded-xl bg-brand-light border border-gray-200">
        <p class="font-bold text-brand-navy text-sm mb-1"><i class="fas fa-hammer text-brand-coral mr-1.5"></i> GNU Make</p>
        <p class="text-xs text-brand-textSecondary mb-0">Reproducible build automation</p>
    </div>
    <div class="p-4 rounded-xl bg-brand-light border border-gray-200">
        <p class="font-bold text-brand-navy text-sm mb-1"><i class="fas fa-file-code text-brand-coral mr-1.5"></i> Startup &amp; Linker</p>
        <p class="text-xs text-brand-textSecondary mb-0">Vector table, <code>.s</code> &amp; <code>.ld</code> + optional CMSIS</p>
    </div>
    <div class="p-4 rounded-xl bg-brand-light border border-gray-200">
        <p class="font-bold text-brand-navy text-sm mb-1"><i class="fas fa-bug text-brand-coral mr-1.5"></i> OpenOCD + GDB</p>
        <p class="text-xs text-brand-textSecondary mb-0">SWD flashing &amp; live ST-LINK debugging</p>
    </div>
</div>

<!-- Table of Contents -->
<div class="toc-box mt-8 mb-10 p-6 bg-brand-light border border-gray-200 rounded-2xl shadow-sm">
    <p class="font-bold text-brand-navy mb-3 text-lg"><i class="fas fa-list-ol mr-2 text-brand-coral"></i> End-to-End STM32 Bare-Metal Roadmap (12 Sections)</p>
    <ol class="space-y-1.5" style="margin:0; padding-left: 1.5rem; line-height: 1.85; font-size: 0.95rem; list-style-type: decimal;">
        <li><a href="#complete-flow" class="font-medium">Understand the Complete Development Flow</a></li>
        <li><a href="#install-tools" class="font-medium">Install Development Tools on Ubuntu</a></li>
        <li><a href="#project-structure" class="font-medium">Understand the Project Structure &amp; Makefile</a></li>
        <li><a href="#startup-sequence" class="font-medium">Understand the Cortex-M4 Startup Sequence</a></li>
        <li><a href="#first-program" class="font-medium">Write Your First Register-Level Program (PA5 LED Blink)</a></li>
        <li><a href="#compile-link" class="font-medium">Compile and Link for Cortex-M4</a></li>
        <li><a href="#hex-bin-inspect" class="font-medium">Generate HEX/BIN Files &amp; Inspect the ELF</a></li>
        <li><a href="#flash-stlink" class="font-medium">Flash Firmware Using OpenOCD &amp; ST-LINK</a></li>
        <li><a href="#debug-gdb" class="font-medium">Debug Firmware Live Using GDB</a></li>
        <li><a href="#linux-tools" class="font-medium">Linux Tools and Their Responsibilities</a></li>
        <li><a href="#startup-linker-sources" class="font-medium">Where to Get Official Startup Files and Linker Scripts</a></li>
        <li><a href="#implementation-milestones" class="font-medium">Recommended 10-Stage Implementation Milestones</a></li>
    </ol>
</div>

<hr>

<h2 id="complete-flow">1. Understand the Complete Development Flow</h2>

<p>
    Before typing a single command, visualize how your C files travel from your Linux editor into the internal Flash memory of the <strong>STM32L476RG</strong> microcontroller:
</p>

<figure>
    <img src="/static/blogs/stm32-baremetal-linux/fig1-build-flash-flow.svg" alt="End-to-End Bare-Metal STM32 Build, Flash and Execution Flow on Linux">
    <figcaption>Figure 1: Complete bare-metal STM32 development pipeline on Ubuntu Linux—from register-level C source to Flash execution on Cortex-M4.</figcaption>
</figure>

<ol>
    <li><strong>C Source Code</strong> (<code>main.c</code>, <code>gpio.c</code>, <code>uart.c</code>) — Application and register-level peripheral drivers.</li>
    <li><strong>ARM GCC Cross-Compiler</strong> (<code>arm-none-eabi-gcc</code>) — Translates C source into ARM Thumb-2 object files (<code>.o</code>).</li>
    <li><strong>Assembler + Linker</strong> — Combines your object files with the startup assembly (<code>startup_stm32l476xx.s</code>) and linker script (<code>STM32L476RGTx_FLASH.ld</code>) to map code and variables into Flash and SRAM.</li>
    <li><strong>Firmware ELF / HEX / BIN</strong> — Produces the debuggable executable (<code>.elf</code>) and flashable images (<code>.hex</code>, <code>.bin</code>).</li>
    <li><strong>OpenOCD + ST-LINK</strong> — Bridges USB on Linux to the target MCU's <strong>SWD (Serial Wire Debug)</strong> interface.</li>
    <li><strong>STM32L476RG Flash Memory</strong> — Firmware is programmed starting at <code>0x08000000</code> and executes directly on the Cortex-M4 core.</li>
</ol>

<hr>

<h2 id="install-tools">2. Install Development Tools on Ubuntu</h2>

<p>
    Install the complete ARM bare-metal cross-compilation, build automation, flashing, and debugging toolchain directly from Ubuntu's official APT repositories:
</p>

{code_block("bash — Install ARM GCC, OpenOCD, GDB & Make on Ubuntu", """sudo apt update
sudo apt install -y \\
    gcc-arm-none-eabi \\
    binutils-arm-none-eabi \\
    libnewlib-arm-none-eabi \\
    gdb-multiarch \\
    openocd \\
    make \\
    git \\
    cmake""")}

<p>Verify that every tool is installed and available on your <code>PATH</code>:</p>

{code_block("bash — Verify Toolchain Installation", """arm-none-eabi-gcc --version
gdb-multiarch --version        # or: arm-none-eabi-gdb --version
openocd --version
make --version""")}

<blockquote>
    <strong>Ubuntu 22.04 / 24.04 Tip:</strong> Modern Ubuntu releases package ARM debugging inside <code>gdb-multiarch</code> instead of a separate <code>arm-none-eabi-gdb</code> binary. Anywhere you see <code>arm-none-eabi-gdb</code> below, you can run <code>gdb-multiarch</code> identically (or alias <code>arm-none-eabi-gdb=gdb-multiarch</code>).
</blockquote>

<hr>

<h2 id="project-structure">3. Understand the Project Structure</h2>

<p>Create a clean, modular workspace directory for your bare-metal firmware:</p>

{code_block("bash — Create Project Directory Tree", """mkdir STM32_BareMetal
cd STM32_BareMetal
mkdir src include startup linker build""")}

<p>Recommended bare-metal directory layout:</p>

{code_block("Project Layout — STM32_BareMetal/", """STM32_BareMetal/
├── src/
│   ├── main.c
│   └── gpio.c
├── include/
│   └── gpio.h
├── startup/
│   └── startup_stm32l476xx.s
├── linker/
│   └── STM32L476RGTx_FLASH.ld
├── build/
└── Makefile""")}

<p>Beyond your own application C code, three infrastructure files make bare-metal development work:</p>

<ul>
    <li><strong>Startup assembly (<code>startup_stm32l476xx.s</code>):</strong> Defines the Cortex-M interrupt vector table, initializes <code>.data</code> and <code>.bss</code> in SRAM, and transfers control to C's <code>main()</code>.</li>
    <li><strong>Linker script (<code>STM32L476RGTx_FLASH.ld</code>):</strong> Defines the exact Flash (<code>0x08000000</code>) and SRAM (<code>0x20000000</code>) memory regions and where code, constants, initialized data, and stack reside.</li>
    <li><strong>Makefile:</strong> Automates cross-compilation, linking, <code>.hex</code>/<code>.bin</code> generation, size inspection, and flashing with a single command.</li>
</ul>

<p>Here is a minimal starter <code>Makefile</code> matching this exact directory structure:</p>

{code_block("Makefile — Minimal Bare-Metal Build & Flash Automation", """CC      = arm-none-eabi-gcc
OBJCOPY = arm-none-eabi-objcopy
SIZE    = arm-none-eabi-size

CPU     = -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
CFLAGS  = $(CPU) -ffreestanding -O0 -g3 -Wall -Wextra -Iinclude
LDFLAGS = $(CPU) -nostartfiles -T linker/STM32L476RGTx_FLASH.ld \\
          -Wl,-Map=build/firmware.map -lgcc -lc -lnosys

all: build/firmware.elf build/firmware.hex build/firmware.bin
\t$(SIZE) build/firmware.elf

build/main.o: src/main.c
\t$(CC) $(CFLAGS) -c $&lt; -o $@

build/startup.o: startup/startup_stm32l476xx.s
\t$(CC) -mcpu=cortex-m4 -mthumb -x assembler-with-cpp -c $&lt; -o $@

build/firmware.elf: build/startup.o build/main.o
\t$(CC) $^ $(LDFLAGS) -o $@

build/firmware.hex: build/firmware.elf
\t$(OBJCOPY) -O ihex $&lt; $@

build/firmware.bin: build/firmware.elf
\t$(OBJCOPY) -O binary $&lt; $@

flash: build/firmware.elf
\topenocd -f interface/stlink.cfg -f target/stm32l4x.cfg \\
\t        -c "program build/firmware.elf verify reset exit"

clean:
\trm -rf build/*.o build/*.elf build/*.hex build/*.bin build/*.map""")}

<hr>

<h2 id="startup-sequence">4. Understand the Startup Sequence</h2>

<p>
    When an STM32 powers up or resets, the CPU does <strong>not</strong> immediately jump to <code>main()</code>. An ARM Cortex-M4 executes a strict hardware-and-startup sequence first:
</p>

<figure>
    <img src="/static/blogs/stm32-baremetal-linux/fig2-cortexm4-startup.svg" alt="ARM Cortex-M4 Boot Sequence and STM32L476RG Flash to SRAM Memory Map">
    <figcaption>Figure 2: Cortex-M4 power-on reset sequence and how startup code initializes .data and .bss between Flash and SRAM.</figcaption>
</figure>

<ol>
    <li><strong>Reset occurs:</strong> The MCU begins boot fetching from the start of Flash (mapped at the reset vector).</li>
    <li><strong>Load initial stack pointer:</strong> The first 32-bit entry in the vector table supplies the initial Main Stack Pointer (<code>MSP</code>, pointing to the top of SRAM <code>_estack</code>).</li>
    <li><strong>Execute <code>Reset_Handler</code>:</strong> The second vector-table entry holds the address of <code>Reset_Handler</code> in startup assembly.</li>
    <li><strong>Initialize memory:</strong> <code>Reset_Handler</code> copies initialized global/static variables (<code>.data</code>) from Flash into SRAM and clears uninitialized globals (<code>.bss</code>) to zero.</li>
    <li><strong>System initialization:</strong> Optional <code>SystemInit()</code> runs to enable the FPU or configure clocks if used.</li>
    <li><strong>Call <code>main()</code>:</strong> Control finally branches to your C <code>main()</code> function.</li>
</ol>

<blockquote>
    <strong>Practical Advice:</strong> For your first project, use ST's official CMSIS startup assembly and linker script so your memory layout and vector table are guaranteed accurate. Write all peripheral drivers yourself at the register level without HAL, and study writing custom startup/linker scripts as a dedicated follow-up exercise.
</blockquote>

<hr>

<h2 id="first-program">5. Write Your First Register-Level Program</h2>

<p>
    On the <strong>NUCLEO-L476RG</strong>, the onboard user LED (<strong>LD2</strong>) is connected to <strong>PA5</strong> (Port A, Pin 5). Create <code>src/main.c</code> with direct memory-mapped register definitions—zero HAL, zero CubeMX generated code:
</p>

{code_block("src/main.c — Bare-Metal Register-Level LED Blink (PA5 on STM32L476RG)", """#include &lt;stdint.h&gt;

#define RCC_BASE        0x40021000UL
#define GPIOA_BASE      0x48000000UL

#define RCC_AHB2ENR     (*(volatile uint32_t *)(RCC_BASE   + 0x4CUL))
#define GPIOA_MODER     (*(volatile uint32_t *)(GPIOA_BASE + 0x00UL))
#define GPIOA_BSRR      (*(volatile uint32_t *)(GPIOA_BASE + 0x18UL))

#define LED_PIN         5U

int main(void)
{
    /* 1. Enable GPIOA clock on AHB2 bus (Bit 0 = GPIOAEN) */
    RCC_AHB2ENR |= (1U &lt;&lt; 0);

    /* 2. Configure PA5 as general-purpose output (MODER5[1:0] = 01) */
    GPIOA_MODER &amp;= ~(3U &lt;&lt; 10);
    GPIOA_MODER |=  (1U &lt;&lt; 10);

    while (1)
    {
        /* Set PA5 HIGH atomically via lower 16 bits of BSRR */
        GPIOA_BSRR = (1U &lt;&lt; LED_PIN);
        for (volatile uint32_t i = 0; i &lt; 500000U; i++) {
            __asm volatile ("nop");
        }

        /* Reset PA5 LOW atomically via upper 16 bits of BSRR */
        GPIOA_BSRR = (1U &lt;&lt; (LED_PIN + 16U));
        for (volatile uint32_t i = 0; i &lt; 500000U; i++) {
            __asm volatile ("nop");
        }
    }
}""")}

<h3>Why Each Register Line Matters</h3>
<ul>
    <li><strong><code>volatile uint32_t *</code>:</strong> Tells GCC that hardware registers can change outside normal program flow and must never be cached in a CPU register or optimized away.</li>
    <li><strong><code>RCC_AHB2ENR |= (1U &lt;&lt; 0)</code>:</strong> All STM32 peripherals are clock-gated off at reset to save power. On the STM32L4 family, GPIO ports sit on the <strong>AHB2</strong> bus, so GPIOA's clock must be enabled before writing to any GPIOA register.</li>
    <li><strong><code>GPIOA_MODER</code> bit pair <code>[11:10]</code>:</strong> Each pin uses 2 mode bits (<code>5 &times; 2 = 10</code>). Clearing both bits with <code>&amp;= ~(3U &lt;&lt; 10)</code> and setting <code>01</code> with <code>|= (1U &lt;&lt; 10)</code> switches PA5 from its reset analog state into push-pull digital output.</li>
    <li><strong><code>GPIOA_BSRR</code> atomic writes:</strong> Writing bit <code>5</code> sets PA5 high and writing bit <code>21</code> (<code>5 + 16</code>) resets PA5 low in a single atomic bus write—safe even when interrupts share the same port.</li>
</ul>

<hr>

<h2 id="compile-link">6. Compile and Link</h2>

<p>
    For the <strong>STM32L476RG</strong>, target the ARM Cortex-M4 architecture with Thumb-2 instructions and hardware single-precision floating point:
</p>

{code_block("Cortex-M4 Target Compiler Flags", """-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard""")}

<h3>Step 1: Compile C Application Code</h3>
{code_block("bash — Compile src/main.c to build/main.o", """arm-none-eabi-gcc \\
    -mcpu=cortex-m4 \\
    -mthumb \\
    -mfpu=fpv4-sp-d16 \\
    -mfloat-abi=hard \\
    -ffreestanding \\
    -O0 \\
    -g3 \\
    -c src/main.c \\
    -o build/main.o""")}

<h3>Step 2: Assemble the Startup File</h3>
{code_block("bash — Assemble startup_stm32l476xx.s to build/startup.o", """arm-none-eabi-gcc \\
    -mcpu=cortex-m4 \\
    -mthumb \\
    -x assembler-with-cpp \\
    -c startup/startup_stm32l476xx.s \\
    -o build/startup.o""")}

<h3>Step 3: Link Objects into an Executable ELF</h3>
{code_block("bash — Link startup.o and main.o Using the STM32L476RG Linker Script", """arm-none-eabi-gcc \\
    -mcpu=cortex-m4 \\
    -mthumb \\
    -mfpu=fpv4-sp-d16 \\
    -mfloat-abi=hard \\
    -nostartfiles \\
    -T linker/STM32L476RGTx_FLASH.ld \\
    -Wl,-Map=build/firmware.map \\
    build/startup.o \\
    build/main.o \\
    -o build/firmware.elf \\
    -lgcc \\
    -lc \\
    -lnosys""")}

<p>
    Ensure the startup file provides the vector table, <code>Reset_Handler</code>, and C runtime initialization (note: if the official ST startup calls <code>SystemInit</code>, either include <code>system_stm32l4xx.c</code> or provide a stub <code>void SystemInit(void) {{}}</code>). The linker script must match the STM32L476RG's exact memory layout (1 MB Flash at <code>0x08000000</code>, 96 KB SRAM1 at <code>0x20000000</code>, 32 KB SRAM2 at <code>0x10000000</code>).
</p>

<hr>

<h2 id="hex-bin-inspect">7. Generate HEX and BIN Files</h2>

<p>Convert the linked <code>.elf</code> into Intel HEX and raw binary images using <code>arm-none-eabi-objcopy</code>:</p>

{code_block("bash — Generate HEX and BIN Firmware Images", """arm-none-eabi-objcopy -O ihex   build/firmware.elf build/firmware.hex
arm-none-eabi-objcopy -O binary build/firmware.elf build/firmware.bin""")}

<p>Inspect Flash/RAM usage, section placement, and generated Thumb-2 disassembly:</p>

{code_block("bash — Inspect Size, Sections, and Disassembly", """arm-none-eabi-size build/firmware.elf
arm-none-eabi-objdump -h build/firmware.elf
arm-none-eabi-objdump -d build/firmware.elf""")}

<h3>Understand the Build Artifacts</h3>
<table>
    <thead>
        <tr>
            <th>File</th>
            <th>Purpose</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><code>firmware.elf</code></td>
            <td>Executable and Linkable Format with symbols and full DWARF debugging information (used by GDB and OpenOCD).</td>
        </tr>
        <tr>
            <td><code>firmware.hex</code></td>
            <td>Intel HEX ASCII representation including destination memory addresses (widely used by bootloaders and production programmers).</td>
        </tr>
        <tr>
            <td><code>firmware.bin</code></td>
            <td>Raw contiguous binary bytes stripped of headers (flashed directly to a specified base address like <code>0x08000000</code>).</td>
        </tr>
        <tr>
            <td><code>firmware.map</code></td>
            <td>Linker map detailing exact memory allocation, section sizes, and symbol addresses across Flash and SRAM.</td>
        </tr>
    </tbody>
</table>

<hr>

<h2 id="flash-stlink">8. Flash Firmware Using ST-LINK</h2>

<p>Connect your <strong>NUCLEO-L476RG</strong> board to your Ubuntu machine over USB and confirm Linux detects the onboard ST-LINK debugger:</p>

{code_block("bash — Verify USB Detection of ST-LINK", """lsusb
# Look for: STMicroelectronics ST-LINK/V2.1""")}

<p>Start the OpenOCD GDB server in Terminal 1:</p>

{code_block("bash — Terminal 1: Launch OpenOCD for STM32L4", """sudo openocd \\
    -f interface/stlink.cfg \\
    -f target/stm32l4x.cfg""")}

<p>Open Terminal 2 and connect GDB to OpenOCD (port <code>3333</code>) to halt the core, flash <code>firmware.elf</code>, and reset-run:</p>

{code_block("bash — Terminal 2: Flash via GDB + OpenOCD", """arm-none-eabi-gdb build/firmware.elf
# (or: gdb-multiarch build/firmware.elf)""")}

{code_block("gdb — Flash Commands Inside GDB", """(gdb) target extended-remote localhost:3333
(gdb) monitor reset halt
(gdb) load
(gdb) monitor reset run
(gdb) quit""")}

<p>
    At this point, the green <strong>LD2 (PA5)</strong> LED on your NUCLEO-L476RG should start blinking—powered 100% by your bare-metal C binary built on Linux!
</p>

<hr>

<h2 id="debug-gdb">9. Debug Firmware Using GDB</h2>

<p>
    With OpenOCD running in Terminal 1, launch GDB in Terminal 2 to step through C instructions, set hardware breakpoints, inspect ARM core registers (<code>r0</code>–<code>r12</code>, <code>sp</code>, <code>lr</code>, <code>pc</code>, <code>xpsr</code>), and read live peripheral registers directly from hardware memory:
</p>

{code_block("bash — Start GDB Debugging Session", """arm-none-eabi-gdb build/firmware.elf""")}

{code_block("gdb — Interactive Bare-Metal Debugging Commands", """(gdb) target extended-remote localhost:3333
(gdb) monitor reset halt
(gdb) break main
(gdb) continue
(gdb) next
(gdb) step
(gdb) info registers
(gdb) x/4wx 0x48000000    # Inspect GPIOA MODER, OTYPER, OSPEEDR, PUPDR live!
(gdb) continue""")}

<p>
    Running <code>x/4wx 0x48000000</code> dumps four 32-bit words starting at <code>GPIOA_BASE</code>—letting you verify your exact bit writes to <code>GPIOA_MODER</code> in real silicon as you step over each line of C.
</p>

<hr>

<h2 id="linux-tools">10. Linux Tools and Their Responsibilities</h2>

<table>
    <thead>
        <tr>
            <th>Tool</th>
            <th>Responsibility in Bare-Metal Workflow</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><strong>GCC (<code>arm-none-eabi-gcc</code>)</strong></td>
            <td>Cross-compiles C source files into ARM Cortex-M object code.</td>
        </tr>
        <tr>
            <td><strong>GNU Assembler (<code>as</code>)</strong></td>
            <td>Assembles startup assembly (<code>startup_stm32l476xx.s</code>) and vector table definitions.</td>
        </tr>
        <tr>
            <td><strong>GNU Linker (<code>ld</code>)</strong></td>
            <td>Combines object files and maps sections (<code>.isr_vector</code>, <code>.text</code>, <code>.data</code>, <code>.bss</code>) into Flash &amp; SRAM using the <code>.ld</code> script.</td>
        </tr>
        <tr>
            <td><strong>Objcopy (<code>arm-none-eabi-objcopy</code>)</strong></td>
            <td>Extracts Intel HEX (<code>.hex</code>) and raw binary (<code>.bin</code>) firmware images from the ELF.</td>
        </tr>
        <tr>
            <td><strong>GNU Make</strong></td>
            <td>Automates incremental compilation, linking, size reporting, and flashing.</td>
        </tr>
        <tr>
            <td><strong>OpenOCD</strong></td>
            <td>Communicates over USB/SWD with the ST-LINK hardware debugger and exposes a GDB server on port <code>3333</code>.</td>
        </tr>
        <tr>
            <td><strong>GDB (<code>gdb-multiarch</code>)</strong></td>
            <td>Loads firmware, controls breakpoints, single-steps C/assembly, and inspects CPU &amp; peripheral registers.</td>
        </tr>
        <tr>
            <td><strong>CMSIS</strong></td>
            <td>Provides standardized ARM Cortex-M core definitions and vendor STM32 peripheral register structs (optional, zero HAL overhead).</td>
        </tr>
    </tbody>
</table>

<hr>

<h2 id="startup-linker-sources">11. Where to Get Startup Files and Linker Scripts</h2>

<p>
    Fetch the official startup assembly, linker script, and optional device header directly from STMicroelectronics' open-source
    <a href="https://github.com/STMicroelectronics/STM32CubeL4" target="_blank" rel="noopener noreferrer" class="text-brand-coral font-bold underline hover:text-brand-navy">STM32CubeL4 GitHub repository</a>.
</p>

<p>Navigate to the CMSIS device directory inside the repository:</p>

{code_block("STM32CubeL4 Directory Paths", """Drivers/CMSIS/Device/ST/STM32L4xx/
├── Include/
│   └── stm32l476xx.h
└── Source/Templates/
    ├── system_stm32l4xx.c
    └── gcc/
        ├── startup_stm32l476xx.s
        └── linker/STM32L476RGTx_FLASH.ld""")}

<ul>
    <li><strong><code>stm32l476xx.h</code></strong> — Complete STM32L476RG peripheral register structs and bitfield masks (optional if you define register addresses manually).</li>
    <li><strong><code>system_stm32l4xx.c</code></strong> — Optional system initialization helper (FPU &amp; default MSI clock support).</li>
    <li><strong><code>startup_stm32l476xx.s</code></strong> — Official GCC startup assembly containing the Cortex-M4 vector table and <code>Reset_Handler</code>.</li>
    <li><strong><code>STM32L476RGTx_FLASH.ld</code></strong> — GCC linker script template defining STM32L476RG Flash and SRAM boundaries.</li>
</ul>

<p>
    <em>Important:</em> These CMSIS files are <strong>not HAL</strong>. They strictly provide silicon-accurate memory maps, register definitions, and boot infrastructure with zero runtime abstraction penalty.
</p>

<hr>

<h2 id="implementation-milestones">12. Recommended Implementation Milestones</h2>

<p>
    Once your first LED blinks from Ubuntu Linux, build your bare-metal driver mastery systematically through these 10 production-oriented engineering milestones:
</p>

<table>
    <thead>
        <tr>
            <th>Milestone</th>
            <th>Deliverable</th>
        </tr>
    </thead>
    <tbody>
        <tr><td><strong>1</strong></td><td>Linux build environment (ARM GCC + Make + OpenOCD + GDB) and bare-metal LED blink</td></tr>
        <tr><td><strong>2</strong></td><td>Own reusable GPIO driver (<code>gpio.h</code> / <code>gpio.c</code>: mode, pull-up/down, speed, atomic read/write)</td></tr>
        <tr><td><strong>3</strong></td><td>Clock configuration driver (RCC: MSI/HSI/HSE, PLL configuration up to 80 MHz, Flash wait states)</td></tr>
        <tr><td><strong>4</strong></td><td>SysTick non-blocking millisecond tick and general-purpose hardware timer / PWM drivers</td></tr>
        <tr><td><strong>5</strong></td><td>UART driver with RX/TX ring buffers and interrupt support (plus <code>printf</code> retargeting)</td></tr>
        <tr><td><strong>6</strong></td><td>SPI and I&sup2;C master bus drivers for external sensors, OLED displays, and flash memory</td></tr>
        <tr><td><strong>7</strong></td><td>CAN (bxCAN) driver with bit timing calculation, acceptance filters, and TX/RX mailboxes</td></tr>
        <tr><td><strong>8</strong></td><td>Interrupt management (EXTI lines, NVIC priority grouping, ISR latency budgeting, HardFault handler)</td></tr>
        <tr><td><strong>9</strong></td><td>Host-side unit testing (mocked register structs) and automated hardware-in-the-loop (HIL) tests</td></tr>
        <tr><td><strong>10</strong></td><td>AUTOSAR-style MCAL (Microcontroller Abstraction Layer) modular driver architecture</td></tr>
    </tbody>
</table>

<div class="my-8 p-6 bg-brand-navy text-white rounded-2xl shadow-lg border-l-4 border-brand-coral">
    <h4 class="font-bold text-white mb-2 text-lg flex items-center gap-2">
        <i class="fas fa-lightbulb text-brand-coral"></i> Architectural Recommendation
    </h4>
    <p class="text-gray-200 text-sm md:text-base leading-relaxed mb-0">
        Build your own STM32 driver framework using <strong>C, CMSIS register definitions, ARM GCC, GNU Make, and OpenOCD</strong>. Avoid HAL entirely so you master the actual silicon registers and hardware behavior—but do <strong>not</strong> unnecessarily rewrite the startup assembly, vector table, and linker script from scratch on Day 1. Use ST's official CMSIS startup/linker templates first, ship working peripheral drivers, and then dive deep into authoring custom startup and linker scripts separately.
    </p>
</div>
"""


def seed_blog():
    post, created = Post.objects.get_or_create(
        slug=SLUG,
        defaults={
            "title": TITLE,
            "author": AUTHOR,
            "excerpt": EXCERPT,
            "content": HTML_CONTENT,
            "image_url": COVER_IMAGE,
            "published_date": timezone.now(),
        },
    )

    if not created:
        post.title = TITLE
        post.author = AUTHOR
        post.excerpt = EXCERPT
        post.content = HTML_CONTENT
        post.image_url = COVER_IMAGE
        post.published_date = timezone.now()
        post.save()
        print(f"Updated existing post '{SLUG}' (ID: {post.id})")
    else:
        print(f"Created new post '{SLUG}' (ID: {post.id})")


if __name__ == "__main__":
    seed_blog()
