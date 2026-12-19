import os
import sys
import django

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "leetcode_clone.settings")
django.setup()

from courses.models import Course


AGENTIC_AI_HTML = """
<div class="space-y-8">
  <!-- Hero Highlight -->
  <div class="bg-brand-navy text-white p-6 md:p-8 rounded-2xl shadow-xl border-l-4 border-brand-coral">
    <div class="flex flex-wrap items-center gap-2 mb-3">
      <span class="px-2.5 py-0.5 rounded-full text-xs font-bold uppercase tracking-wider bg-brand-coral text-white">4-Day Intensive Crash Course</span>
      <span class="text-xs text-gray-300 font-mono">28–31 Dec 2026 &bull; Mon–Thu &bull; 8:00 AM – 11:00 AM IST</span>
    </div>
    <h3 class="text-2xl font-extrabold mb-3 text-white">
      Agentic AI using Python: From LLM APIs to Autonomous Multi-Agent Workflows
    </h3>
    <p class="text-gray-300 text-sm md:text-base leading-relaxed mb-5">
      Go from calling basic LLM APIs to engineering reliable, tool-using, RAG-powered, and multi-agent Python systems in four intensive, code-first morning sessions. Every concept is built from first principles in Python before applying modern agent frameworks.
    </p>
    <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-3 pt-4 border-t border-white/10 text-xs md:text-sm text-gray-200">
      <div class="flex items-center gap-2"><i class="fas fa-video text-brand-coral"></i> <span><strong>Live Zoom Meetings</strong> (3 hrs/day &bull; 12 hrs total)</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-film text-brand-coral"></i> <span><strong>Recorded Videos</strong> uploaded same day on LMS</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-graduation-cap text-brand-coral"></i> <span><strong>LMS Facility</strong>: slides, notebooks, code &amp; quizzes</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-chalkboard-teacher text-brand-coral"></i> <span><strong>Trainer:</strong> Kamal Kumar Mukiri</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-rupee-sign text-brand-coral"></i> <span><strong>Fee:</strong> &#8377;2,500/- incl. GST (Students: &#8377;1,500/-)</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-certificate text-brand-coral"></i> <span><strong>Hands-On Capstone</strong> + Completion Certificate</span></div>
    </div>
  </div>

  <!-- Delivery & Prerequisites -->
  <div class="grid md:grid-cols-2 gap-6">
    <div class="bg-gray-50 p-6 rounded-2xl border border-gray-200/80">
      <h4 class="text-lg font-bold text-brand-navy mb-3 flex items-center gap-2">
        <i class="fas fa-clipboard-check text-brand-coral"></i> Prerequisites
      </h4>
      <ul class="space-y-2 text-sm text-brand-textSecondary">
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>Python basics:</strong> functions, dictionaries, JSON handling, and virtual environments (<code>venv</code>/<code>pip</code>).</li>
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>Laptop setup:</strong> Windows, Linux, or macOS with Python 3.10+, VS Code, and stable internet for Zoom.</li>
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>No prior AI/ML needed:</strong> LLM internals, embeddings, and agent patterns are taught from scratch.</li>
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>API / Local models:</strong> Works with free-tier Gemini / OpenAI API keys or local Ollama models (setup guide provided on LMS).</li>
      </ul>
    </div>
    <div class="bg-gray-50 p-6 rounded-2xl border border-gray-200/80">
      <h4 class="text-lg font-bold text-brand-navy mb-3 flex items-center gap-2">
        <i class="fas fa-laptop-house text-brand-coral"></i> Delivery, LMS &amp; Support
      </h4>
      <ul class="space-y-2 text-sm text-brand-textSecondary">
        <li><i class="fas fa-video text-brand-coral mr-2"></i><strong>Live Zoom Sessions:</strong> Interactive coding, live architecture walkthroughs, and Q&amp;A every day (8:00 AM – 11:00 AM IST).</li>
        <li><i class="fas fa-film text-brand-coral mr-2"></i><strong>Recorded Videos:</strong> Full HD session recordings posted on the LMS for 3 months of revision access.</li>
        <li><i class="fas fa-book-open text-brand-coral mr-2"></i><strong>LMS Facility:</strong> Structured day-wise modules, starter Python repositories, Jupyter notebooks, quizzes, and capstone checklist.</li>
        <li><i class="fas fa-layer-group text-brand-coral mr-2"></i><strong>Non-Overlapping Schedule:</strong> Combine seamlessly with afternoon STM32 (12:00 PM) and evening Rust (3:30 PM) crash courses.</li>
      </ul>
    </div>
  </div>

  <!-- Day-by-Day Curriculum -->
  <div>
    <div class="flex flex-wrap items-center justify-between gap-2 mb-6 pb-2 border-b-2 border-brand-coral">
      <h3 class="text-2xl font-bold text-brand-navy flex items-center gap-2">
        <i class="fas fa-calendar-day text-brand-coral"></i> Day-by-Day Curriculum (4 Days &bull; 12 Hours)
      </h3>
      <span class="text-xs font-mono text-gray-500 font-semibold">Mon 28 Dec – Thu 31 Dec 2026 &bull; 8:00 AM – 11:00 AM</span>
    </div>

    <div class="space-y-5">
      <!-- Day 1 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 1 (Mon, 28 Dec):</span> LLM Foundations, Structured Outputs &amp; Python API Workflows</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">8:00 AM – 11:00 AM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; LLM mechanics for engineers: tokens, context windows, temperature, system/developer/user roles, and when to use deterministic workflows vs. autonomous agents.</li>
          <li>&bull; Setting up clean Python agent projects (<code>venv</code>/<code>uv</code>, <code>.env</code> secrets) and invoking cloud (OpenAI / Gemini) &amp; local (Ollama) models cleanly.</li>
          <li>&bull; Reliable prompt engineering patterns, JSON Schema enforcement, and validated structured outputs using <strong>Pydantic</strong>.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-brand-coral/10 border border-brand-coral/20 rounded-xl px-3.5 py-2">
          <i class="fas fa-flask text-brand-coral mr-1.5"></i> <strong>Day 1 Lab:</strong> Build a Python Structured Data Extractor &amp; Document Triage CLI with Pydantic validation, retries, and fallback handling.
        </p>
      </div>

      <!-- Day 2 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 2 (Tue, 29 Dec):</span> Function Calling, Tool Design &amp; Building a ReAct Agent from Scratch</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">8:00 AM – 11:00 AM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; Anatomy of an AI Agent: Perception &rarr; Planning/Reasoning &rarr; Tool Execution &rarr; Observation (the ReAct loop).</li>
          <li>&bull; Designing safe Python tools with strict schemas: REST API calls, local file inspection, web/data lookup, and SQLite query tools.</li>
          <li>&bull; Implementing a complete multi-step Agent loop in pure Python (no black-box magic): tool dispatch, error recovery, max-step budgets, and loop guards.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-brand-coral/10 border border-brand-coral/20 rounded-xl px-3.5 py-2">
          <i class="fas fa-flask text-brand-coral mr-1.5"></i> <strong>Day 2 Lab:</strong> Build a scratch-built Python Autonomous Automation Agent that inspects files, queries data, calls APIs, and produces verified reports.
        </p>
      </div>

      <!-- Day 3 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 3 (Wed, 30 Dec):</span> Agentic RAG, Memory &amp; Stateful Workflows (LangGraph &amp; MCP)</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">8:00 AM – 11:00 AM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; Grounding agents on private data: document chunking strategies, embeddings, vector databases (Chroma/FAISS), and hybrid/Agentic RAG.</li>
          <li>&bull; Short-term conversation state vs. persistent long-term memory across sessions.</li>
          <li>&bull; Building stateful, resumable agent workflows with <strong>LangGraph</strong>, human-in-the-loop checkpoints, and connecting standardized tools via <strong>MCP (Model Context Protocol)</strong>.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-brand-coral/10 border border-brand-coral/20 rounded-xl px-3.5 py-2">
          <i class="fas fa-flask text-brand-coral mr-1.5"></i> <strong>Day 3 Lab:</strong> Build an Agentic RAG Technical Assistant that dynamically chooses between querying your PDF/Markdown knowledge base and invoking live Python tools.
        </p>
      </div>

      <!-- Day 4 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 4 (Thu, 31 Dec):</span> Multi-Agent Systems, Guardrails, Evals &amp; Capstone Project</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">8:00 AM – 11:00 AM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; Multi-agent orchestration patterns: Router, Planner–Executor, Supervisor–Worker, and Reflection/Critic loops.</li>
          <li>&bull; Production NFRs for agents: guardrails, prompt-injection defenses, latency &amp; token cost control, observability tracing, and automated evaluation suites.</li>
          <li>&bull; Packaging your agent behind a clean FastAPI / Streamlit interface ready for real users.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-green-50 border border-green-200 rounded-xl px-3.5 py-2">
          <i class="fas fa-trophy text-green-600 mr-1.5"></i> <strong>Day 4 Capstone:</strong> Deploy an end-to-end Multi-Agent Engineering &amp; Research Assistant with RAG, live tools, guardrails, and an automated evaluation harness.
        </p>
      </div>
    </div>
  </div>
</div>
"""


STM32_HTML = """
<div class="space-y-8">
  <!-- Hero Highlight -->
  <div class="bg-brand-navy text-white p-6 md:p-8 rounded-2xl shadow-xl border-l-4 border-brand-coral">
    <div class="flex flex-wrap items-center gap-2 mb-3">
      <span class="px-2.5 py-0.5 rounded-full text-xs font-bold uppercase tracking-wider bg-brand-coral text-white">4-Day Intensive Crash Course</span>
      <span class="text-xs text-gray-300 font-mono">28–31 Dec 2026 &bull; Mon–Thu &bull; 12:00 PM – 3:00 PM IST</span>
    </div>
    <h3 class="text-2xl font-extrabold mb-3 text-white">
      STM32 Programming: Fast-Track Embedded Firmware from Registers &amp; CubeIDE to Peripherals &amp; Debugging
    </h3>
    <p class="text-gray-300 text-sm md:text-base leading-relaxed mb-5">
      A high-impact, hands-on 4-day crash course designed to take you from ARM Cortex-M fundamentals and STM32CubeIDE setup to confident peripheral firmware development—covering GPIO, Interrupts, Timers, PWM, ADC, UART, DMA, I&sup2;C, SPI, and live ST-LINK hardware debugging.
    </p>
    <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-3 pt-4 border-t border-white/10 text-xs md:text-sm text-gray-200">
      <div class="flex items-center gap-2"><i class="fas fa-video text-brand-coral"></i> <span><strong>Live Zoom Meetings</strong> (3 hrs/day &bull; 12 hrs total)</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-film text-brand-coral"></i> <span><strong>Recorded Videos</strong> uploaded same day on LMS</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-graduation-cap text-brand-coral"></i> <span><strong>LMS Facility</strong>: CubeIDE labs, schematics &amp; quizzes</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-chalkboard-teacher text-brand-coral"></i> <span><strong>Trainer:</strong> Kamal Kumar Mukiri</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-rupee-sign text-brand-coral"></i> <span><strong>Fee:</strong> &#8377;2,500/- incl. GST (Students: &#8377;1,500/-)</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-microchip text-brand-coral"></i> <span><strong>Live Board Demos</strong> + Firmware Capstone</span></div>
    </div>
  </div>

  <!-- Delivery & Prerequisites -->
  <div class="grid md:grid-cols-2 gap-6">
    <div class="bg-gray-50 p-6 rounded-2xl border border-gray-200/80">
      <h4 class="text-lg font-bold text-brand-navy mb-3 flex items-center gap-2">
        <i class="fas fa-clipboard-check text-brand-coral"></i> Prerequisites
      </h4>
      <ul class="space-y-2 text-sm text-brand-textSecondary">
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>C programming basics:</strong> variables, pointers, structs, loops, and bitwise operations (<code>&amp;</code>, <code>|</code>, <code>&lt;&lt;</code>).</li>
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>Software setup:</strong> Windows, Linux, or macOS laptop with <strong>STM32CubeIDE</strong> installed (step-by-step guide shared on LMS before Day 1).</li>
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>Hardware (recommended, optional):</strong> An STM32 Nucleo board (e.g., NUCLEO-F446RE or NUCLEO-L476RG) + USB cable. Live camera hardware demos &amp; simulator workflow are included for learners without a board.</li>
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>Electronics basics:</strong> Elementary familiarity with voltage, LEDs, and pull-up/pull-down resistors is helpful.</li>
      </ul>
    </div>
    <div class="bg-gray-50 p-6 rounded-2xl border border-gray-200/80">
      <h4 class="text-lg font-bold text-brand-navy mb-3 flex items-center gap-2">
        <i class="fas fa-laptop-house text-brand-coral"></i> Delivery, LMS &amp; Support
      </h4>
      <ul class="space-y-2 text-sm text-brand-textSecondary">
        <li><i class="fas fa-video text-brand-coral mr-2"></i><strong>Live Zoom Sessions:</strong> Real-time CubeMX configuration, register walkthroughs, and live board flashing (12:00 PM – 3:00 PM IST).</li>
        <li><i class="fas fa-film text-brand-coral mr-2"></i><strong>Recorded Videos:</strong> Full HD recordings with code &amp; debugger screen capture hosted on LMS for 3 months.</li>
        <li><i class="fas fa-book-open text-brand-coral mr-2"></i><strong>LMS Facility:</strong> Starter STM32CubeIDE projects, pinout/register cheat sheets, wiring diagrams, quizzes, and lab checklists.</li>
        <li><i class="fas fa-layer-group text-brand-coral mr-2"></i><strong>Non-Overlapping Schedule:</strong> Pairs directly with Agentic AI (8:00 AM) and Rust Programming (3:30 PM) crash courses.</li>
      </ul>
    </div>
  </div>

  <!-- Day-by-Day Curriculum -->
  <div>
    <div class="flex flex-wrap items-center justify-between gap-2 mb-6 pb-2 border-b-2 border-brand-coral">
      <h3 class="text-2xl font-bold text-brand-navy flex items-center gap-2">
        <i class="fas fa-calendar-day text-brand-coral"></i> Day-by-Day Curriculum (4 Days &bull; 12 Hours)
      </h3>
      <span class="text-xs font-mono text-gray-500 font-semibold">Mon 28 Dec – Thu 31 Dec 2026 &bull; 12:00 PM – 3:00 PM</span>
    </div>

    <div class="space-y-5">
      <!-- Day 1 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 1 (Mon, 28 Dec):</span> ARM Cortex-M Architecture, STM32CubeIDE &amp; GPIO Mastery</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">12:00 PM – 3:00 PM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; Inside an STM32 MCU: ARM Cortex-M core, Flash/SRAM memory map, AHB/APB peripheral buses, RCC clock tree, and reset/boot sequence.</li>
          <li>&bull; Embedded C essentials for microcontrollers: <code>volatile</code>, fixed-width types (<code>stdint.h</code>), bit masking, and memory-mapped I/O registers.</li>
          <li>&bull; STM32CubeMX + STM32CubeIDE workflow: pinout setup, clock configuration, HAL project generation, and preserving safe user-code blocks.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-brand-coral/10 border border-brand-coral/20 rounded-xl px-3.5 py-2">
          <i class="fas fa-flask text-brand-coral mr-1.5"></i> <strong>Day 1 Lab:</strong> Build LED patterns &amp; push-button input control with software debouncing, and inspect live GPIO registers over ST-LINK/SWD.
        </p>
      </div>

      <!-- Day 2 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 2 (Tue, 29 Dec):</span> Interrupts (EXTI &amp; NVIC), Hardware Timers, PWM &amp; ADC</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">12:00 PM – 3:00 PM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; Moving from blocking delays to event-driven firmware: EXTI external interrupts, NVIC priority grouping, and clean, fast ISR coding rules.</li>
          <li>&bull; General-purpose Timers: calculating prescaler (<code>PSC</code>) and auto-reload (<code>ARR</code>) values for exact periodic ticks without <code>HAL_Delay()</code>.</li>
          <li>&bull; PWM waveform generation (LED dimming, servo/motor speed control) and ADC configuration for sampling analog sensors accurately.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-brand-coral/10 border border-brand-coral/20 rounded-xl px-3.5 py-2">
          <i class="fas fa-flask text-brand-coral mr-1.5"></i> <strong>Day 2 Lab:</strong> Interrupt-driven mode switcher + Timer-based PWM brightness/servo controller + live ADC analog sensor sampling.
        </p>
      </div>

      <!-- Day 3 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 3 (Wed, 30 Dec):</span> Serial Protocols: UART, DMA, I&sup2;C &amp; SPI Interfacing</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">12:00 PM – 3:00 PM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; USART/UART communication in Polling, Interrupt, and DMA modes; <code>printf</code> retargeting over ST-LINK VCP and building a command parser.</li>
          <li>&bull; DMA fundamentals: offloading peripheral data transfers from the CPU with normal and circular buffers.</li>
          <li>&bull; I&sup2;C and SPI bus engineering: 7-bit addressing, pull-ups, ACK/NACK, CPOL/CPHA clock modes, and reading real sensor registers (BME280/MPU6050) + OLED displays.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-brand-coral/10 border border-brand-coral/20 rounded-xl px-3.5 py-2">
          <i class="fas fa-flask text-brand-coral mr-1.5"></i> <strong>Day 3 Lab:</strong> Non-blocking UART + DMA telemetry console paired with an I&sup2;C sensor / SSD1306 OLED live readout.
        </p>
      </div>

      <!-- Day 4 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 4 (Thu, 31 Dec):</span> Firmware Architecture, Hardware Debugging &amp; Mini Capstone</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">12:00 PM – 3:00 PM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; Professional STM32 debugging: SWD hardware breakpoints, Live Expressions, SWV/ITM trace, Peripheral Register views, and diagnosing HardFaults.</li>
          <li>&bull; Designing clean bare-metal firmware: event-driven Finite State Machines (FSM), ring buffers, and separating drivers from application logic.</li>
          <li>&bull; Production resilience: Independent Watchdog (IWDG) recovery and low-power Sleep modes.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-green-50 border border-green-200 rounded-xl px-3.5 py-2">
          <i class="fas fa-trophy text-green-600 mr-1.5"></i> <strong>Day 4 Capstone:</strong> Smart STM32 Sensor Monitor &amp; Actuator Controller combining ADC/I&sup2;C sensing, PWM output, UART DMA CLI, FSM control, and Watchdog protection.
        </p>
      </div>
    </div>
  </div>
</div>
"""


RUST_HTML = """
<div class="space-y-8">
  <!-- Hero Highlight -->
  <div class="bg-brand-navy text-white p-6 md:p-8 rounded-2xl shadow-xl border-l-4 border-brand-coral">
    <div class="flex flex-wrap items-center gap-2 mb-3">
      <span class="px-2.5 py-0.5 rounded-full text-xs font-bold uppercase tracking-wider bg-brand-coral text-white">4-Day Intensive Crash Course</span>
      <span class="text-xs text-gray-300 font-mono">28–31 Dec 2026 &bull; Mon–Thu &bull; 3:30 PM – 6:30 PM IST</span>
    </div>
    <h3 class="text-2xl font-extrabold mb-3 text-white">
      Rust Programming: Memory-Safe Systems &amp; Modern Application Development in 4 Days
    </h3>
    <p class="text-gray-300 text-sm md:text-base leading-relaxed mb-5">
      Conquer Rust&rsquo;s ownership model, borrow checker, lifetimes, traits, error handling, and fearless concurrency in four focused evening sessions. Designed for C/C++, Python, Java, and embedded engineers who want practical fluency in Rust fast.
    </p>
    <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-3 pt-4 border-t border-white/10 text-xs md:text-sm text-gray-200">
      <div class="flex items-center gap-2"><i class="fas fa-video text-brand-coral"></i> <span><strong>Live Zoom Meetings</strong> (3 hrs/day &bull; 12 hrs total)</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-film text-brand-coral"></i> <span><strong>Recorded Videos</strong> uploaded same day on LMS</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-graduation-cap text-brand-coral"></i> <span><strong>LMS Facility</strong>: Cargo labs, visual guides &amp; quizzes</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-chalkboard-teacher text-brand-coral"></i> <span><strong>Trainer:</strong> Kamal Kumar Mukiri</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-rupee-sign text-brand-coral"></i> <span><strong>Fee:</strong> &#8377;2,500/- incl. GST (Students: &#8377;1,500/-)</span></div>
      <div class="flex items-center gap-2"><i class="fas fa-shield-alt text-brand-coral"></i> <span><strong>Concurrent CLI Capstone</strong> + Certificate</span></div>
    </div>
  </div>

  <!-- Delivery & Prerequisites -->
  <div class="grid md:grid-cols-2 gap-6">
    <div class="bg-gray-50 p-6 rounded-2xl border border-gray-200/80">
      <h4 class="text-lg font-bold text-brand-navy mb-3 flex items-center gap-2">
        <i class="fas fa-clipboard-check text-brand-coral"></i> Prerequisites
      </h4>
      <ul class="space-y-2 text-sm text-brand-textSecondary">
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>Programming experience:</strong> Basic familiarity with any language (C, C++, Python, Java, or Go) — variables, loops, and functions.</li>
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>Toolchain setup:</strong> Laptop (Windows, Linux, or macOS) with <code>rustup</code> / <code>cargo</code> and VS Code (with <code>rust-analyzer</code>) installed.</li>
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>No prior Rust required:</strong> Ownership, borrowing, and lifetimes are taught step-by-step with clear memory diagrams.</li>
        <li><i class="fas fa-check text-brand-coral mr-2"></i><strong>C/C++ &amp; Embedded friendly:</strong> Includes practical comparisons to C/C++ pointers, memory safety, and zero-cost abstractions.</li>
      </ul>
    </div>
    <div class="bg-gray-50 p-6 rounded-2xl border border-gray-200/80">
      <h4 class="text-lg font-bold text-brand-navy mb-3 flex items-center gap-2">
        <i class="fas fa-laptop-house text-brand-coral"></i> Delivery, LMS &amp; Support
      </h4>
      <ul class="space-y-2 text-sm text-brand-textSecondary">
        <li><i class="fas fa-video text-brand-coral mr-2"></i><strong>Live Zoom Sessions:</strong> Live compiler-driven coding, borrow-checker troubleshooting, and interactive Q&amp;A (3:30 PM – 6:30 PM IST).</li>
        <li><i class="fas fa-film text-brand-coral mr-2"></i><strong>Recorded Videos:</strong> Same-day HD Zoom recordings hosted on the LMS for 3 months of on-demand review.</li>
        <li><i class="fas fa-book-open text-brand-coral mr-2"></i><strong>LMS Facility:</strong> Cargo exercise repos, ownership &amp; lifetime cheat sheets, quizzes, and reference notes.</li>
        <li><i class="fas fa-layer-group text-brand-coral mr-2"></i><strong>Non-Overlapping Schedule:</strong> Fits cleanly after Agentic AI (8:00 AM) and STM32 Programming (12:00 PM) crash courses.</li>
      </ul>
    </div>
  </div>

  <!-- Day-by-Day Curriculum -->
  <div>
    <div class="flex flex-wrap items-center justify-between gap-2 mb-6 pb-2 border-b-2 border-brand-coral">
      <h3 class="text-2xl font-bold text-brand-navy flex items-center gap-2">
        <i class="fas fa-calendar-day text-brand-coral"></i> Day-by-Day Curriculum (4 Days &bull; 12 Hours)
      </h3>
      <span class="text-xs font-mono text-gray-500 font-semibold">Mon 28 Dec – Thu 31 Dec 2026 &bull; 3:30 PM – 6:30 PM</span>
    </div>

    <div class="space-y-5">
      <!-- Day 1 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 1 (Mon, 28 Dec):</span> Rust Fundamentals, Cargo Toolchain &amp; Memory-Safety Mindset</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">3:30 PM – 6:30 PM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; Why Rust? Eliminating null-pointer crashes, buffer overflows, use-after-free, and data races at compile time with zero garbage-collection overhead.</li>
          <li>&bull; Mastering the Rust workflow: <code>rustup</code>, <code>cargo</code>, <code>rustfmt</code>, <code>clippy</code>, and <code>rust-analyzer</code> in VS Code.</li>
          <li>&bull; Variables, immutability by default, shadowing, scalar &amp; compound types, expression-oriented control flow, functions, and built-in unit testing.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-brand-coral/10 border border-brand-coral/20 rounded-xl px-3.5 py-2">
          <i class="fas fa-flask text-brand-coral mr-1.5"></i> <strong>Day 1 Lab:</strong> Build and unit-test a fast, <code>clippy</code>-clean CLI stats &amp; converter utility using Cargo.
        </p>
      </div>

      <!-- Day 2 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 2 (Tue, 29 Dec):</span> Ownership, Borrowing, Slices &amp; Lifetimes Demystified</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">3:30 PM – 6:30 PM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; Stack vs. Heap in Rust: Move semantics, <code>Copy</code> vs. <code>Clone</code>, and deterministic resource cleanup via <code>Drop</code> (RAII).</li>
          <li>&bull; References &amp; Borrowing rules: shared immutable (<code>&amp;T</code>) vs. exclusive mutable (<code>&amp;mut T</code>) references—understanding and working with the borrow checker.</li>
          <li>&bull; Slices (<code>&amp;str</code> vs. <code>String</code>, <code>&amp;[T]</code>) and practical Lifetime annotations (<code>'a</code>) without fighting the compiler.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-brand-coral/10 border border-brand-coral/20 rounded-xl px-3.5 py-2">
          <i class="fas fa-flask text-brand-coral mr-1.5"></i> <strong>Day 2 Lab:</strong> Translate classic C/C++ memory bugs into compile-time-safe Rust and build a zero-copy log tokenizer using slices and lifetimes.
        </p>
      </div>

      <!-- Day 3 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 3 (Wed, 30 Dec):</span> Structs, Enums, Pattern Matching, Error Handling &amp; Traits</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">3:30 PM – 6:30 PM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; Domain modeling with <code>struct</code>s, rich algebraic <code>enum</code>s, methods (<code>impl</code>), and exhaustive <code>match</code> / <code>if let</code> pattern matching.</li>
          <li>&bull; Idiomatic error handling without exceptions: <code>Option&lt;T&gt;</code>, <code>Result&lt;T, E&gt;</code>, the <code>?</code> propagation operator, and custom error enums.</li>
          <li>&bull; Generics, Traits (Rust&rsquo;s zero-cost polymorphism), trait bounds, collections (<code>Vec</code>, <code>HashMap</code>), closures, and zero-cost Iterator pipelines.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-brand-coral/10 border border-brand-coral/20 rounded-xl px-3.5 py-2">
          <i class="fas fa-flask text-brand-coral mr-1.5"></i> <strong>Day 3 Lab:</strong> Build a strongly-typed configuration &amp; telemetry filter library using custom error types, traits, and iterator chains.
        </p>
      </div>

      <!-- Day 4 -->
      <div class="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 class="text-lg font-bold text-brand-navy"><span class="text-brand-coral">Day 4 (Thu, 31 Dec):</span> Smart Pointers, Fearless Concurrency, Crates &amp; Capstone</h4>
          <span class="px-2.5 py-1 rounded-full bg-brand-navy/10 text-brand-navy text-xs font-bold">3:30 PM – 6:30 PM (3 hrs)</span>
        </div>
        <ul class="space-y-1.5 text-sm text-brand-textSecondary mb-3">
          <li>&bull; Smart pointers in real code: <code>Box&lt;T&gt;</code>, <code>Rc&lt;T&gt;</code>, <code>Arc&lt;T&gt;</code>, <code>RefCell&lt;T&gt;</code>, and <code>Mutex&lt;T&gt;</code>.</li>
          <li>&bull; Fearless concurrency: OS threads, message passing (<code>mpsc</code> channels), shared-state <code>Arc&lt;Mutex&lt;T&gt;&gt;</code>, <code>Send</code>/<code>Sync</code> guarantees, and intro to async Rust.</li>
          <li>&bull; Productive Rust crates (<code>clap</code>, <code>serde</code>, <code>anyhow</code>), clean module organization, integration tests, and next steps toward Embedded/Systems Rust.</li>
        </ul>
        <p class="text-xs font-semibold text-brand-navy bg-green-50 border border-green-200 rounded-xl px-3.5 py-2">
          <i class="fas fa-trophy text-green-600 mr-1.5"></i> <strong>Day 4 Capstone:</strong> Build a Multi-Threaded Concurrent Log Analyzer &amp; JSON Report CLI powered by threads, channels, <code>clap</code>, and <code>serde</code>.
        </p>
      </div>
    </div>
  </div>
</div>
"""


CRASH_COURSES = [
    {
        "slug": "agentic-ai-using-python-crash-course",
        "title": "Agentic AI using Python (Crash Course)",
        "short_description": "4-Day Live Crash Course (28–31 Dec 2026, 8:00 AM – 11:00 AM IST): Build LLM workflows, tool-calling ReAct agents, Agentic RAG, LangGraph/MCP, and multi-agent Python systems with Zoom, LMS & recordings.",
        "description": AGENTIC_AI_HTML,
        "duration_weeks": 0,
        "duration_hours": 12,
        "skill_level": "Beginner to Intermediate",
        "technologies": "Python, LLM APIs, Pydantic, Tool Calling, ReAct Agents, Agentic RAG, Chroma/FAISS, LangGraph, MCP, Guardrails, Evals",
        "fee": "₹2,500/- (incl. GST)",
        "timing": "Mon–Thu • 8:00 AM – 11:00 AM IST",
        "start_date": "28–31 December 2026 (Monday–Thursday)",
        "trainers": "Kamal Kumar Mukiri",
        "recordings_info": "Same-day HD Zoom session recordings hosted on LMS (3 months access).",
        "materials_info": "Dedicated LMS facility with slides, Jupyter notebooks, Python starter repos, quizzes & capstone guide.",
        "prerequisites": "Basic Python programming (functions, dicts, pip/venv) and a laptop with Python 3.10+ & internet. No prior AI/ML required.",
        "training_mode": "Live Online via Zoom + LMS Portal",
        "image": "https://images.unsplash.com/photo-1677442136019-21780ecad995?auto=format&fit=crop&q=80&w=800",
    },
    {
        "slug": "stm32-programming-crash-course",
        "title": "STM32 Programming (Crash Course)",
        "short_description": "4-Day Live Crash Course (28–31 Dec 2026, 12:00 PM – 3:00 PM IST): Fast-track STM32 firmware development with CubeIDE, GPIO, EXTI/NVIC interrupts, Timers, PWM, ADC, UART, DMA, I2C, SPI & ST-LINK debugging.",
        "description": STM32_HTML,
        "duration_weeks": 0,
        "duration_hours": 12,
        "skill_level": "Beginner to Intermediate",
        "technologies": "Embedded C, ARM Cortex-M, STM32CubeMX, STM32CubeIDE, HAL, GPIO, EXTI, NVIC, Timers, PWM, ADC, UART, DMA, I2C, SPI, ST-LINK",
        "fee": "₹2,500/- (incl. GST)",
        "timing": "Mon–Thu • 12:00 PM – 3:00 PM IST",
        "start_date": "28–31 December 2026 (Monday–Thursday)",
        "trainers": "Kamal Kumar Mukiri",
        "recordings_info": "Same-day HD Zoom session recordings hosted on LMS (3 months access).",
        "materials_info": "Dedicated LMS facility with CubeIDE starter projects, register cheat sheets, circuit diagrams, quizzes & lab manuals.",
        "prerequisites": "Basic C programming (pointers, structs, bitwise ops) and a laptop with STM32CubeIDE. STM32 Nucleo board recommended but optional.",
        "training_mode": "Live Online via Zoom + LMS Portal",
        "image": "https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&q=80&w=800",
    },
    {
        "slug": "rust-programming-crash-course",
        "title": "Rust Programming (Crash Course)",
        "short_description": "4-Day Live Crash Course (28–31 Dec 2026, 3:30 PM – 6:30 PM IST): Master Cargo, ownership, borrowing, lifetimes, enums, traits, error handling, smart pointers, and fearless concurrency with Zoom, LMS & recordings.",
        "description": RUST_HTML,
        "duration_weeks": 0,
        "duration_hours": 12,
        "skill_level": "Beginner to Intermediate",
        "technologies": "Rust, Cargo, Clippy, Ownership & Borrowing, Lifetimes, Enums, Pattern Matching, Traits, Generics, Result/Option, Concurrency, Serde, Clap",
        "fee": "₹2,500/- (incl. GST)",
        "timing": "Mon–Thu • 3:30 PM – 6:30 PM IST",
        "start_date": "28–31 December 2026 (Monday–Thursday)",
        "trainers": "Kamal Kumar Mukiri",
        "recordings_info": "Same-day HD Zoom session recordings hosted on LMS (3 months access).",
        "materials_info": "Dedicated LMS facility with Cargo project templates, ownership visual guides, exercises, quizzes & reference notes.",
        "prerequisites": "Familiarity with any programming language (C, C++, Python, or Java) and a laptop with rustup/Cargo and VS Code installed.",
        "training_mode": "Live Online via Zoom + LMS Portal",
        "image": "https://images.unsplash.com/photo-1555066931-4365d14bab8c?auto=format&fit=crop&q=80&w=800",
    },
]


def seed():
    for data in CRASH_COURSES:
        slug = data["slug"]
        defaults = {k: v for k, v in data.items() if k != "slug"}
        course, created = Course.objects.update_or_create(slug=slug, defaults=defaults)
        print(f"{'Created' if created else 'Updated'}: {course.title} (ID: {course.id}, slug: {course.slug})")


if __name__ == "__main__":
    seed()
