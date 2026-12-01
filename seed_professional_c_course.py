import os
import django
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "leetcode_clone.settings")
django.setup()

from courses.models import Course

html_content = """
<div class="space-y-8">
  <!-- Hero Feature Overview -->
  <div class="bg-brand-navy text-white p-6 md:p-8 rounded-2xl shadow-xl border-l-4 border-brand-coral relative overflow-hidden">
    <div class="relative z-10">
      <div class="flex items-center gap-2 mb-3">
        <span class="px-2.5 py-0.5 rounded-full text-xs font-bold uppercase tracking-wider bg-brand-coral text-white">Production Standard</span>
        <span class="text-xs text-gray-300 font-mono">C11 / C17 / C23 • MISRA C:2012 • CERT C</span>
      </div>
      <h3 class="text-2xl font-black mb-3 text-white">
        Professional C in Embedded Systems: Architecture, Firmware & Real-Time Engineering
      </h3>
      <p class="text-gray-300 text-sm md:text-base leading-relaxed mb-6 max-w-3xl">
        Develop professional C engineers capable of designing, implementing, debugging, testing, optimizing, and maintaining reliable firmware and systems software across Linux POSIX environments and bare-metal ARM Cortex-M microcontrollers.
      </p>
      <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-3 pt-4 border-t border-white/10 text-xs md:text-sm text-gray-200">
        <div class="flex items-center gap-2"><i class="fas fa-check-circle text-brand-coral"></i> <span><strong>10 Structured Parts</strong> (P1 to P10)</span></div>
        <div class="flex items-center gap-2"><i class="fas fa-check-circle text-brand-coral"></i> <span><strong>42 In-Depth Masterclass Modules</strong></span></div>
        <div class="flex items-center gap-2"><i class="fas fa-check-circle text-brand-coral"></i> <span><strong>8 Production Capstone Projects</strong></span></div>
        <div class="flex items-center gap-2"><i class="fas fa-check-circle text-brand-coral"></i> <span><strong>POSIX Linux + ARM Cortex-M</strong></span></div>
        <div class="flex items-center gap-2"><i class="fas fa-check-circle text-brand-coral"></i> <span><strong>MISRA C:2012 & CERT C Rules</strong></span></div>
        <div class="flex items-center gap-2"><i class="fas fa-check-circle text-brand-coral"></i> <span><strong>Full Digital Reference Handbook</strong></span></div>
      </div>
    </div>
  </div>

  <!-- Live Batch Highlight Card -->
  <div class="bg-gradient-to-r from-brand-coral/10 via-orange-50/50 to-white p-5 rounded-2xl border border-brand-coral/30 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
    <div class="flex items-start gap-3.5">
      <div class="w-10 h-10 rounded-xl bg-brand-coral text-white flex items-center justify-center flex-shrink-0 mt-0.5 shadow-md">
        <i class="fas fa-calendar-star text-lg"></i>
      </div>
      <div>
        <span class="text-xs font-bold uppercase tracking-wider text-brand-coral">Upcoming Instructor-Led Batch</span>
        <h4 class="text-base font-bold text-brand-navy">Starts 3rd Dec 2026 to 23rd Dec 2026</h4>
        <p class="text-xs text-brand-textSecondary mt-0.5">Monday to Friday • 6:00 PM – 7:30 PM IST • Interactive Live Classes with Doubt Clearing</p>
      </div>
    </div>
    <div class="flex items-center gap-3 self-end md:self-auto">
      <span class="px-3 py-1 bg-green-100 text-green-800 rounded-full text-xs font-bold border border-green-200">₹8000/- + GST</span>
      <a href="/courses/professional-c-in-embedded-systems/book/" target="_blank" class="px-4 py-2 bg-brand-navy text-white text-xs font-bold rounded-lg hover:bg-opacity-90 transition-all flex items-center gap-1.5 shadow">
        <i class="fas fa-book-open text-brand-coral"></i> Read Handbook
      </a>
    </div>
  </div>

  <!-- 10 Parts Curriculum Dashboard (Expandable Accordion) -->
  <div>
    <div class="flex items-center justify-between mb-6 pb-2 border-b-2 border-brand-coral">
      <h3 class="text-2xl font-bold text-brand-navy flex items-center gap-2">
        <i class="fas fa-layer-group text-brand-coral"></i> Course Dashboard & Curriculum
      </h3>
      <span class="text-xs font-mono text-gray-500 font-semibold">10 Parts • 42 Modules • 8 Capstones</span>
    </div>

    <div class="space-y-4">
      
      <!-- P1 -->
      <details class="group bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden transition-all duration-200 open:border-brand-coral/50 open:shadow-md" open>
        <summary class="flex items-center justify-between p-5 cursor-pointer select-none bg-gray-50/70 hover:bg-gray-100/80 transition-colors list-none">
          <div class="flex items-center gap-3">
            <span class="px-3 py-1 rounded-lg text-xs font-bold font-mono bg-brand-coral text-white shadow-sm">P1</span>
            <div>
              <h4 class="text-base md:text-lg font-bold text-brand-navy leading-tight">C Programming Foundations</h4>
              <p class="text-xs text-brand-textSecondary mt-0.5">Modules 01–06 • Execution models, compilation pipeline, data types, operators & state machines</p>
            </div>
          </div>
          <span class="text-brand-coral transform group-open:rotate-180 transition-transform duration-200 text-sm font-bold ml-4">▼</span>
        </summary>
        <div class="p-5 border-t border-gray-100 bg-white">
          <p class="text-sm text-gray-600 mb-4 leading-relaxed">
            Covers computer architecture fundamentals, the 4-stage GCC/Clang compilation pipeline (preprocessing, parsing, code generation, assembler, linker), ELF executable structures, IEEE-754 floating point representation, integer promotions, bitwise masks, modular software design, and table-driven Finite State Machines (FSM).
          </p>
          <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod01-intro-to-c.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 1: Intro to C & Software Dev</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">45m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod02-compilation-and-build-process.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 2: Compilation & Build Process</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod03-data-types-and-variables.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 3: C Data Types & Variables</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">50m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod04-operators-and-expressions.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 4: Operators & Expressions</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">45m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod05-control-flow.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 5: Control Flow & State Machines</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod06-functions-and-modularity.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 6: Functions & Modular Design</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">50m &rarr;</span>
            </a>
          </div>
        </div>
      </details>

      <!-- P2 -->
      <details class="group bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden transition-all duration-200 open:border-brand-coral/50 open:shadow-md">
        <summary class="flex items-center justify-between p-5 cursor-pointer select-none bg-gray-50/70 hover:bg-gray-100/80 transition-colors list-none">
          <div class="flex items-center gap-3">
            <span class="px-3 py-1 rounded-lg text-xs font-bold font-mono bg-brand-coral text-white shadow-sm">P2</span>
            <div>
              <h4 class="text-base md:text-lg font-bold text-brand-navy leading-tight">Memory & Data Structures</h4>
              <p class="text-xs text-brand-textSecondary mt-0.5">Modules 07–11 • Pointers, memory alignment, callbacks, bitfields & allocators</p>
            </div>
          </div>
          <span class="text-brand-coral transform group-open:rotate-180 transition-transform duration-200 text-sm font-bold ml-4">▼</span>
        </summary>
        <div class="p-5 border-t border-gray-100 bg-white">
          <p class="text-sm text-gray-600 mb-4 leading-relaxed">
            Deep dive into pointer arithmetic, multi-level indirection, function pointers, event callbacks, dispatch tables, memory layout of structures, CPU alignment rules, bitfields, union punning, custom slab allocators, and deterministic ring buffers without dynamic heap fragmentation.
          </p>
          <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod07-pointers-and-memory-fundamentals.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 7: Pointers & Memory Architecture</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod08-pointer-arithmetic-and-arrays.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 8: Pointer Arithmetic & Arrays</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod09-function-pointers-and-callbacks.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 9: Function Pointers & Callbacks</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">50m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod10-structures-unions-and-bitfields.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 10: Structures, Alignment & Bitfields</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod11-dynamic-memory-and-custom-allocators.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 11: Dynamic Memory & Allocators</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">65m &rarr;</span>
            </a>
          </div>
        </div>
      </details>

      <!-- P3 -->
      <details class="group bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden transition-all duration-200 open:border-brand-coral/50 open:shadow-md">
        <summary class="flex items-center justify-between p-5 cursor-pointer select-none bg-gray-50/70 hover:bg-gray-100/80 transition-colors list-none">
          <div class="flex items-center gap-3">
            <span class="px-3 py-1 rounded-lg text-xs font-bold font-mono bg-brand-coral text-white shadow-sm">P3</span>
            <div>
              <h4 class="text-base md:text-lg font-bold text-brand-navy leading-tight">Advanced C Programming</h4>
              <p class="text-xs text-brand-textSecondary mt-0.5">Modules 12–16 • Preprocessor metaprogramming, qualifiers, inline assembly & compiler LTO</p>
            </div>
          </div>
          <span class="text-brand-coral transform group-open:rotate-180 transition-transform duration-200 text-sm font-bold ml-4">▼</span>
        </summary>
        <div class="p-5 border-t border-gray-100 bg-white">
          <p class="text-sm text-gray-600 mb-4 leading-relaxed">
            Advanced C language mechanics including X-Macros, token pasting, const/volatile/restrict semantics, ARM/x86 inline assembly constraints, GNU C attributes (__attribute__((packed, section, constructor))), compiler optimization pipelines, vectorization, and Link-Time Optimization (LTO).
          </p>
          <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod12-preprocessor-metaprogramming.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 12: Preprocessor Metaprogramming & X-Macros</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod13-type-qualifiers-and-storage.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 13: Type Qualifiers & Storage Classes</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">50m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod14-inline-assembly-and-hardware.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 14: Inline Assembly & Hardware Control</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod15-gnu-c-extensions-and-attributes.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 15: GNU C Extensions & Attributes</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">50m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod16-compiler-optimizations-and-lto.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 16: Compiler Optimizations & LTO</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
          </div>
        </div>
      </details>

      <!-- P4 -->
      <details class="group bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden transition-all duration-200 open:border-brand-coral/50 open:shadow-md">
        <summary class="flex items-center justify-between p-5 cursor-pointer select-none bg-gray-50/70 hover:bg-gray-100/80 transition-colors list-none">
          <div class="flex items-center gap-3">
            <span class="px-3 py-1 rounded-lg text-xs font-bold font-mono bg-brand-coral text-white shadow-sm">P4</span>
            <div>
              <h4 class="text-base md:text-lg font-bold text-brand-navy leading-tight">Linux & Engineering Tools</h4>
              <p class="text-xs text-brand-textSecondary mt-0.5">Modules 17–21 • Make, CMake, GDB core dumps, Valgrind, ASan & Linux perf</p>
            </div>
          </div>
          <span class="text-brand-coral transform group-open:rotate-180 transition-transform duration-200 text-sm font-bold ml-4">▼</span>
        </summary>
        <div class="p-5 border-t border-gray-100 bg-white">
          <p class="text-sm text-gray-600 mb-4 leading-relaxed">
            Professional engineering toolchains including GNU Make, modern CMake, command-line GDB debugging, crash dump post-mortem forensics, Valgrind memory leak checks, AddressSanitizer (ASan), UndefinedBehaviorSanitizer (UBSan), static analysis (Cppcheck, Clang-Tidy), and Linux perf profiling.
          </p>
          <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod17-build-systems-make-and-cmake.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 17: Build Systems (Make & CMake)</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod18-gdb-debugging-and-core-dumps.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 18: GDB Debugging & Core Dumps</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">65m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod19-valgrind-and-sanitizers.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 19: Valgrind & Sanitizers (ASan/UBSan)</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">50m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod20-static-analysis-tools.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 20: Static Analysis (Cppcheck & Clang-Tidy)</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">45m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod21-linux-profiling-and-perf.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 21: Linux Profiling & perf</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
          </div>
        </div>
      </details>

      <!-- P5 -->
      <details class="group bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden transition-all duration-200 open:border-brand-coral/50 open:shadow-md">
        <summary class="flex items-center justify-between p-5 cursor-pointer select-none bg-gray-50/70 hover:bg-gray-100/80 transition-colors list-none">
          <div class="flex items-center gap-3">
            <span class="px-3 py-1 rounded-lg text-xs font-bold font-mono bg-brand-coral text-white shadow-sm">P5</span>
            <div>
              <h4 class="text-base md:text-lg font-bold text-brand-navy leading-tight">Testing & QA Engineering</h4>
              <p class="text-xs text-brand-textSecondary mt-0.5">Modules 22–25 • Unity, CMock, hardware HAL simulation, gcov/lcov & CI/CD</p>
            </div>
          </div>
          <span class="text-brand-coral transform group-open:rotate-180 transition-transform duration-200 text-sm font-bold ml-4">▼</span>
        </summary>
        <div class="p-5 border-t border-gray-100 bg-white">
          <p class="text-sm text-gray-600 mb-4 leading-relaxed">
            Industrial automated test-driven development: unit testing with Unity, mock frameworks (CMock), mocking hardware peripheral registers, line/branch coverage reporting with gcov & lcov, and automated CI/CD pipelines for firmware and C projects.
          </p>
          <div class="grid sm:grid-cols-2 lg:grid-cols-2 gap-2.5">
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod22-unit-testing-unity-cmock.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 22: Unit Testing with Unity & CMock</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod23-mocking-hardware-and-hal.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 23: Mocking Hardware & HAL</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">50m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod24-code-coverage-gcov-lcov.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 24: Code Coverage (gcov & lcov)</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">45m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod25-cicd-for-embedded-c.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 25: CI/CD Pipelines for Embedded C</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">50m &rarr;</span>
            </a>
          </div>
        </div>
      </details>

      <!-- P6 -->
      <details class="group bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden transition-all duration-200 open:border-brand-coral/50 open:shadow-md">
        <summary class="flex items-center justify-between p-5 cursor-pointer select-none bg-gray-50/70 hover:bg-gray-100/80 transition-colors list-none">
          <div class="flex items-center gap-3">
            <span class="px-3 py-1 rounded-lg text-xs font-bold font-mono bg-brand-coral text-white shadow-sm">P6</span>
            <div>
              <h4 class="text-base md:text-lg font-bold text-brand-navy leading-tight">Linux System Programming</h4>
              <p class="text-xs text-brand-textSecondary mt-0.5">Modules 26–32 • POSIX I/O, epoll multiplexing, IPC, pthreads, signals & sockets</p>
            </div>
          </div>
          <span class="text-brand-coral transform group-open:rotate-180 transition-transform duration-200 text-sm font-bold ml-4">▼</span>
        </summary>
        <div class="p-5 border-t border-gray-100 bg-white">
          <p class="text-sm text-gray-600 mb-4 leading-relaxed">
            Linux POSIX systems engineering: file descriptors, atomic I/O, scalable event loops using non-blocking epoll, process lifecycle (fork/exec/waitpid), POSIX IPC (pipes, shared memory, semaphores), multithreaded concurrency (pthreads, mutexes, condvars), real-time signals, and BSD network socket programming.
          </p>
          <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod26-file-descriptors-and-posix-io.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 26: File Descriptors & POSIX I/O</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod27-scalable-io-multiplexing-epoll.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 27: Scalable I/O Multiplexing (epoll)</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod28-process-lifecycle-and-ipc.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 28: Process Lifecycle & IPC</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod29-posix-threads-and-concurrency.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 29: POSIX Threads & Concurrency</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod30-thread-synchronization-and-locks.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 30: Thread Synchronization & Locks</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod31-posix-signals-and-timers.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 31: POSIX Signals & Timers</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">50m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod32-network-sockets-programming.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 32: Network Sockets Programming</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
          </div>
        </div>
      </details>

      <!-- P7 -->
      <details class="group bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden transition-all duration-200 open:border-brand-coral/50 open:shadow-md">
        <summary class="flex items-center justify-between p-5 cursor-pointer select-none bg-gray-50/70 hover:bg-gray-100/80 transition-colors list-none">
          <div class="flex items-center gap-3">
            <span class="px-3 py-1 rounded-lg text-xs font-bold font-mono bg-brand-coral text-white shadow-sm">P7</span>
            <div>
              <h4 class="text-base md:text-lg font-bold text-brand-navy leading-tight">Embedded C & Firmware</h4>
              <p class="text-xs text-brand-textSecondary mt-0.5">Modules 33–37 • MMIO, linker scripts, startup code, NVIC interrupts & FreeRTOS</p>
            </div>
          </div>
          <span class="text-brand-coral transform group-open:rotate-180 transition-transform duration-200 text-sm font-bold ml-4">▼</span>
        </summary>
        <div class="p-5 border-t border-gray-100 bg-white">
          <p class="text-sm text-gray-600 mb-4 leading-relaxed">
            Bare-metal silicon programming on ARM Cortex-M: memory-mapped I/O (MMIO), custom GNU linker scripts (.ld), memory maps, vector table relocation, C runtime reset startup sequence, Nested Vectored Interrupt Controller (NVIC), safe ISR design, and FreeRTOS preemptive kernel scheduling.
          </p>
          <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod33-hardware-interfacing-and-mmio.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 33: Hardware Interfacing & MMIO</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod34-linker-scripts-and-memory-maps.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 34: Linker Scripts & Memory Maps</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod35-startup-code-and-reset-sequence.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 35: Startup Code & Reset Sequence</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">50m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod36-interrupts-nvic-and-concurrency.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 36: Interrupts, NVIC & Concurrency</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">65m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod37-rtos-fundamentals-and-freertos.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 37: RTOS Fundamentals & FreeRTOS</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
          </div>
        </div>
      </details>

      <!-- P8 -->
      <details class="group bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden transition-all duration-200 open:border-brand-coral/50 open:shadow-md">
        <summary class="flex items-center justify-between p-5 cursor-pointer select-none bg-gray-50/70 hover:bg-gray-100/80 transition-colors list-none">
          <div class="flex items-center gap-3">
            <span class="px-3 py-1 rounded-lg text-xs font-bold font-mono bg-brand-coral text-white shadow-sm">P8</span>
            <div>
              <h4 class="text-base md:text-lg font-bold text-brand-navy leading-tight">Secure C Programming</h4>
              <p class="text-xs text-brand-textSecondary mt-0.5">Modules 38–39 • MISRA C:2012 compliance, SEI CERT C & defensive software hardening</p>
            </div>
          </div>
          <span class="text-brand-coral transform group-open:rotate-180 transition-transform duration-200 text-sm font-bold ml-4">▼</span>
        </summary>
        <div class="p-5 border-t border-gray-100 bg-white">
          <p class="text-sm text-gray-600 mb-4 leading-relaxed">
            Safety-critical and defense-in-depth coding standards: MISRA C:2012 compliance matrix, SEI CERT C secure guidelines, eliminating undefined behavior (UB), preventing buffer overflows, integer wrap handling, reentrancy validation, and static verification enforcement.
          </p>
          <div class="grid sm:grid-cols-2 lg:grid-cols-2 gap-2.5">
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod38-misra-c-compliance.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 38: MISRA C:2012 Compliance</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod39-cert-c-and-defensive-coding.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 39: CERT C & Defensive Coding</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
          </div>
        </div>
      </details>

      <!-- P9 -->
      <details class="group bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden transition-all duration-200 open:border-brand-coral/50 open:shadow-md">
        <summary class="flex items-center justify-between p-5 cursor-pointer select-none bg-gray-50/70 hover:bg-gray-100/80 transition-colors list-none">
          <div class="flex items-center gap-3">
            <span class="px-3 py-1 rounded-lg text-xs font-bold font-mono bg-brand-coral text-white shadow-sm">P9</span>
            <div>
              <h4 class="text-base md:text-lg font-bold text-brand-navy leading-tight">Software Architecture</h4>
              <p class="text-xs text-brand-textSecondary mt-0.5">Modules 40–42 • Layered HAL drivers, object-oriented patterns in C & Pub/Sub event brokers</p>
            </div>
          </div>
          <span class="text-brand-coral transform group-open:rotate-180 transition-transform duration-200 text-sm font-bold ml-4">▼</span>
        </summary>
        <div class="p-5 border-t border-gray-100 bg-white">
          <p class="text-sm text-gray-600 mb-4 leading-relaxed">
            Enterprise software design for systems: clean layered Hardware Abstraction Layers (HAL), object-oriented design in pure C (polymorphic virtual tables, encapsulation), and decoupled zero-copy publish-subscribe event runtimes.
          </p>
          <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod40-layered-hal-and-driver-design.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 40: Layered HAL & Device Driver Design</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">60m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod41-oop-patterns-and-interfaces.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 41: OOP Patterns & Interfaces in C</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/mod42-publish-subscribe-event-runtimes.html" target="_blank" class="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 hover:border-brand-coral/40 hover:bg-white text-xs font-medium text-brand-navy flex items-center justify-between group/link">
              <span>Mod 42: Event-Driven & Pub/Sub Runtimes</span>
              <span class="text-[10px] text-gray-400 group-hover/link:text-brand-coral">55m &rarr;</span>
            </a>
          </div>
        </div>
      </details>

      <!-- P10 -->
      <details class="group bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden transition-all duration-200 open:border-brand-coral/50 open:shadow-md" open>
        <summary class="flex items-center justify-between p-5 cursor-pointer select-none bg-blue-50/60 hover:bg-blue-100/70 transition-colors list-none">
          <div class="flex items-center gap-3">
            <span class="px-3 py-1 rounded-lg text-xs font-bold font-mono bg-blue-600 text-white shadow-sm">P10</span>
            <div>
              <h4 class="text-base md:text-lg font-bold text-brand-navy leading-tight">Capstone Projects</h4>
              <p class="text-xs text-brand-textSecondary mt-0.5">8 Production Projects • Bootloaders, memory allocators, DMA engines, RTOS & network daemons</p>
            </div>
          </div>
          <span class="text-brand-coral transform group-open:rotate-180 transition-transform duration-200 text-sm font-bold ml-4">▼</span>
        </summary>
        <div class="p-5 border-t border-gray-100 bg-white">
          <p class="text-sm text-gray-600 mb-4 leading-relaxed">
            Consolidate your knowledge by architecting and delivering 8 industrial-grade engineering projects with full build scripts, defensive validations, and test suites:
          </p>
          <div class="grid sm:grid-cols-2 gap-3">
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/capstone01-bare-metal-bootloader.html" target="_blank" class="p-3 rounded-xl border border-gray-100 bg-gray-50/70 hover:border-brand-coral hover:bg-white transition-all group/p">
              <div class="flex items-center justify-between mb-1">
                <span class="text-xs font-bold text-brand-coral">Capstone 01</span>
                <span class="text-[10px] text-gray-400 font-mono">90 min</span>
              </div>
              <h5 class="text-sm font-bold text-brand-navy group-hover/p:text-brand-coral transition-colors">Bare-Metal Bootloader</h5>
              <p class="text-xs text-gray-500 mt-1">CRC32 verification, vector remap, Flash programming engine.</p>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/capstone02-memory-pool-allocator.html" target="_blank" class="p-3 rounded-xl border border-gray-100 bg-gray-50/70 hover:border-brand-coral hover:bg-white transition-all group/p">
              <div class="flex items-center justify-between mb-1">
                <span class="text-xs font-bold text-brand-coral">Capstone 02</span>
                <span class="text-[10px] text-gray-400 font-mono">90 min</span>
              </div>
              <h5 class="text-sm font-bold text-brand-navy group-hover/p:text-brand-coral transition-colors">Deterministic Memory Pool Allocator</h5>
              <p class="text-xs text-gray-500 mt-1">O(1) allocation/free, canary guards, zero-fragmentation blocks.</p>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/capstone03-dma-serial-engine.html" target="_blank" class="p-3 rounded-xl border border-gray-100 bg-gray-50/70 hover:border-brand-coral hover:bg-white transition-all group/p">
              <div class="flex items-center justify-between mb-1">
                <span class="text-xs font-bold text-brand-coral">Capstone 03</span>
                <span class="text-[10px] text-gray-400 font-mono">90 min</span>
              </div>
              <h5 class="text-sm font-bold text-brand-navy group-hover/p:text-brand-coral transition-colors">DMA Serial Protocol Engine</h5>
              <p class="text-xs text-gray-500 mt-1">Zero-copy circular ring buffer with idle line frame detection.</p>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/capstone04-preemptive-rtos-kernel.html" target="_blank" class="p-3 rounded-xl border border-gray-100 bg-gray-50/70 hover:border-brand-coral hover:bg-white transition-all group/p">
              <div class="flex items-center justify-between mb-1">
                <span class="text-xs font-bold text-brand-coral">Capstone 04</span>
                <span class="text-[10px] text-gray-400 font-mono">120 min</span>
              </div>
              <h5 class="text-sm font-bold text-brand-navy group-hover/p:text-brand-coral transition-colors">Preemptive RTOS Kernel</h5>
              <p class="text-xs text-gray-500 mt-1">PendSV context switcher, TCB scheduler, priority ready queues.</p>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/capstone05-embedded-cli-shell.html" target="_blank" class="p-3 rounded-xl border border-gray-100 bg-gray-50/70 hover:border-brand-coral hover:bg-white transition-all group/p">
              <div class="flex items-center justify-between mb-1">
                <span class="text-xs font-bold text-brand-coral">Capstone 05</span>
                <span class="text-[10px] text-gray-400 font-mono">80 min</span>
              </div>
              <h5 class="text-sm font-bold text-brand-navy group-hover/p:text-brand-coral transition-colors">Embedded CLI Shell with Tab Completion</h5>
              <p class="text-xs text-gray-500 mt-1">VT100 ANSI sequences, command table dispatch, history buffer.</p>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/capstone06-misra-sensor-fusion.html" target="_blank" class="p-3 rounded-xl border border-gray-100 bg-gray-50/70 hover:border-brand-coral hover:bg-white transition-all group/p">
              <div class="flex items-center justify-between mb-1">
                <span class="text-xs font-bold text-brand-coral">Capstone 06</span>
                <span class="text-[10px] text-gray-400 font-mono">90 min</span>
              </div>
              <h5 class="text-sm font-bold text-brand-navy group-hover/p:text-brand-coral transition-colors">MISRA-Compliant Sensor Fusion Pipeline</h5>
              <p class="text-xs text-gray-500 mt-1">ISO 26262 coding standard, fixed-point filters, fault fallback.</p>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/capstone07-crash-dump-analyzer.html" target="_blank" class="p-3 rounded-xl border border-gray-100 bg-gray-50/70 hover:border-brand-coral hover:bg-white transition-all group/p">
              <div class="flex items-center justify-between mb-1">
                <span class="text-xs font-bold text-brand-coral">Capstone 07</span>
                <span class="text-[10px] text-gray-400 font-mono">90 min</span>
              </div>
              <h5 class="text-sm font-bold text-brand-navy group-hover/p:text-brand-coral transition-colors">Crash Dump Diagnostic Engine</h5>
              <p class="text-xs text-gray-500 mt-1">HardFault unwinding, register snapshot decoder, stack backtrace.</p>
            </a>
            <a href="/courses/professional-c-in-embedded-systems/book/chapters/capstone08-posix-epoll-daemon.html" target="_blank" class="p-3 rounded-xl border border-gray-100 bg-gray-50/70 hover:border-brand-coral hover:bg-white transition-all group/p">
              <div class="flex items-center justify-between mb-1">
                <span class="text-xs font-bold text-brand-coral">Capstone 08</span>
                <span class="text-[10px] text-gray-400 font-mono">100 min</span>
              </div>
              <h5 class="text-sm font-bold text-brand-navy group-hover/p:text-brand-coral transition-colors">POSIX Non-Blocking epoll Daemon</h5>
              <p class="text-xs text-gray-500 mt-1">Edge-triggered I/O event multiplexer, high-concurrency client broker.</p>
            </a>
          </div>
        </div>
      </details>

    </div>
  </div>
</div>
"""

course, created = Course.objects.update_or_create(
    slug="professional-c-in-embedded-systems",
    defaults={
        "title": "Professional C in Embedded Systems",
        "short_description": "Master professional C programming for embedded systems, Linux system programming, firmware, and safety-critical architectures (MISRA/CERT C).",
        "description": html_content,
        "duration_weeks": 8,
        "duration_hours": 32,
        "skill_level": "Intermediate to Advanced",
        "technologies": "C11/C17, Embedded C, ARM Cortex-M, Linux POSIX, GDB, CMake, FreeRTOS, MISRA C",
        "fee": "₹8000/- + GST",
        "timing": "Mon to Fri • 6:00 PM – 7:30 PM IST",
        "start_date": "Starts 3rd Dec 2026 to 23rd Dec 2026 (Live Interactive Classes)",
        "trainers": "Kamal Kumar Mukiri & Industry Architects",
        "recordings_info": "Full HD Session Recordings & Lifetime Access",
        "materials_info": "Digital Handbook, Linker Scripts, Drivers & Capstone Repositories",
        "prerequisites": "Basic C programming familiarity and understanding of computer architecture.",
        "training_mode": "Live Online & Interactive Hands-on Labs",
    }
)

print(f"Course '{course.title}' (slug: {course.slug}) {'created' if created else 'updated'} successfully!")
