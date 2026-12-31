// 70 Curated Runnable Rust Examples with Memory & Ownership Explanations

const RUST_EXAMPLES = {
    "1. Basics & Variables": {
        "Hello World": {
            explanation: "Every Rust executable starts in fn main(). println! is a macro (note the '!') that writes formatted text to standard output.",
            code: `fn main() {
    println!("Hello, Rustacean!");
    println!("Welcome to the Rust Visual Memory Debugger.");
}`
        },
        "Variables & Mutability": {
            explanation: "Variables in Rust are immutable by default. Adding 'mut' allows in-place mutation of the value stored in the same stack slot.",
            code: `fn main() {
    let x = 5;
    println!("Immutable x = {}", x);

    let mut y = 10;
    println!("Initial y = {}", y);
    y = 25;
    println!("Updated y = {}", y);
}`
        },
        "Variable Shadowing": {
            explanation: "Shadowing declares a brand-new variable with the same name using 'let'. Unlike 'mut', shadowing can even change the variable's type.",
            code: `fn main() {
    let count = 5;
    let count = count + 1;
    let count = count * 2;
    println!("Shadowed count = {}", count);

    let spaces = "   ";
    let spaces = spaces.len();
    println!("Length of spaces = {}", spaces);
}`
        },
        "Scalar Types & Tuples": {
            explanation: "Primitives (i32, f64, bool, char) and fixed-size tuples live entirely on the Stack with known compile-time sizes.",
            code: `fn main() {
    let age: i32 = 28;
    let pi: f64 = 3.14159;
    let active: bool = true;
    let grade: char = 'A';
    let point: (i32, i32) = (10, 20);

    let (px, py) = point;
    println!("age={} pi={:.2} active={} grade={}", age, pi, active, grade);
    println!("point=({}, {})", px, py);
}`
        },
        "Constants & Control Flow": {
            explanation: "Constants are inlined at compile time and require explicit type annotations. In Rust, 'if' is an expression that directly returns a value.",
            code: `const MAX_RETRIES: u32 = 3;

fn main() {
    let attempts = 2;
    let status = if attempts <= MAX_RETRIES {
        "Allowed"
    } else {
        "Blocked"
    };
    println!("Attempts: {} / {} -> {}", attempts, MAX_RETRIES, status);
}`
        }
    },

    "2. Ownership & Moves": {
        "String Move Semantics": {
            explanation: "String owns a heap buffer. Assigning s2 = s1 moves ownership to s2 without copying heap bytes; s1 becomes Moved so double-free is impossible.",
            code: `fn main() {
    let s1 = String::from("hello");
    let s2 = s1; // Ownership moves from s1 -> s2

    println!("s2 owns the heap string: {}", s2);
    // println!("{}", s1); // Compile error: s1 was moved!
}`
        },
        "Copy vs Move (i32 vs String)": {
            explanation: "Stack-only primitives like i32 implement the Copy trait, so y = x duplicates the value and both stay Owned. Heap types like String move instead.",
            code: `fn main() {
    let x = 42;
    let y = x; // Copy: both x and y remain Owned on stack

    let a = String::from("Rust");
    let b = a; // Move: ownership transfers from a to b

    println!("x = {}, y = {}", x, y);
    println!("b = {}", b);
}`
        },
        "Box Ownership Transfer (Heap Preserved)": {
            explanation: "Box::new(100) allocates 100 on the Heap. When b2 = b1 and b3 = b2 execute, the Stack pointer moves and the exact same Heap block stays alive under the new owner!",
            code: `fn main() {
    let b1 = Box::new(100);
    let b2 = b1; // b1 is Moved; b2 now owns the same heap memory
    let b3 = b2; // b2 is Moved; b3 now owns the same heap memory

    println!("b3 still points to heap value: {}", b3);
}`
        },
        "Clone vs Move": {
            explanation: "Calling .clone() explicitly allocates a second independent Heap buffer so both s1 and s2 remain active Owned variables.",
            code: `fn main() {
    let s1 = String::from("deep copy");
    let s2 = s1.clone(); // Allocates a second heap buffer

    println!("s1 = {} | s2 = {}", s1, s2);
}`
        },
        "Ownership Across Functions": {
            explanation: "Passing a String by value moves it into the callee; returning a String moves ownership back out to the caller's stack frame.",
            code: `fn wrap_greeting(mut name: String) -> String {
    name.push_str("!");
    name
}

fn main() {
    let raw = String::from("Hello, Rust");
    let greeting = wrap_greeting(raw); // raw moves in, result moves out
    println!("{}", greeting);
}`
        }
    },

    "3. Borrowing & References": {
        "Immutable Borrows (Multiple Readers)": {
            explanation: "You can create any number of simultaneous immutable references (&T) to a value. Readers can inspect the data without taking ownership.",
            code: `fn main() {
    let s = String::from("shared read");
    let r1 = &s;
    let r2 = &s;

    println!("r1 = {}, r2 = {}, owner s = {}", r1, r2, s);
}`
        },
        "Mutable Borrow (Exclusive Writer)": {
            explanation: "A mutable reference (&mut T) grants exclusive write access. While r_mut is active, no other read or write reference to msg is allowed.",
            code: `fn main() {
    let mut msg = String::from("Hello");
    let r_mut = &mut msg;
    r_mut.push_str(", World!");

    println!("Modified via &mut: {}", r_mut);
}`
        },
        "Scoped Non-Lexical Borrows": {
            explanation: "Once a mutable borrow's scope ends (or after its last use), the borrow is released and a new mutable borrow can safely begin.",
            code: `fn main() {
    let mut data = String::from("Step 1");

    {
        let r1 = &mut data;
        r1.push_str(" -> Step 2");
        println!("Inner scope: {}", r1);
    } // r1 ends here

    let r2 = &mut data;
    r2.push_str(" -> Step 3");
    println!("Outer scope: {}", r2);
}`
        },
        "Borrowing in Functions": {
            explanation: "Functions that only need to read or mutate data should accept &T or &mut T so callers retain ownership after the call returns.",
            code: `fn count_len(text: &String) -> usize {
    text.len()
}

fn append_tag(text: &mut String) {
    text.push_str(" [OK]");
}

fn main() {
    let mut note = String::from("Firmware ready");
    let len = count_len(&note);
    append_tag(&mut note);
    println!("{} (initial len: {})", note, len);
}`
        },
        "Dereferencing & Modifying Stack Values": {
            explanation: "Using *r dereferences a mutable reference to directly read or overwrite the target stack variable's value.",
            code: `fn main() {
    let mut score = 10;
    let score_ref = &mut score;
    *score_ref += 15;

    println!("Updated score = {}", score);
}`
        }
    },

    "4. Stack, Heap & Smart Pointers": {
        "Complete Stack vs Heap Memory Map": {
            explanation: "Great showcase for Step Line-by-Line! Combines Stack primitives, immutable & mutable borrows, Heap Box/Vec/String allocations, and a String move.",
            code: `fn main() {
    let x = 42;
    let r = &x;
    let mut msg = String::from("Hi");
    let r_mut = &mut msg;
    r_mut.push_str(" Rust");
    let boxed = Box::new(100);
    let mut nums = vec![1, 2, 3];
    nums.push(4);
    let s1 = String::from("owned");
    let s2 = s1;
    println!("x={} r={} msg={} boxed={} nums={:?} s2={}", x, r, r_mut, boxed, nums, s2);
}`
        },
        "Box Heap Allocation & Deref": {
            explanation: "Box<T> stores a fixed-size pointer on the Stack while placing the payload on the Heap. Dereferencing (*b) accesses the heap value seamlessly.",
            code: `fn main() {
    let stack_val = 50;
    let heap_val = Box::new(50);

    let sum = stack_val + *heap_val;
    println!("stack={} + heap={} = {}", stack_val, *heap_val, sum);
}`
        },
        "Recursive Linked List with Box": {
            explanation: "Recursive types need a known compile-time size. Wrapping the recursive node in Box<List> gives the enum a fixed pointer size on the stack.",
            code: `#[derive(Debug)]
enum List {
    Cons(i32, Box<List>),
    Nil,
}

fn main() {
    let list = List::Cons(1, Box::new(List::Cons(2, Box::new(List::Cons(3, Box::new(List::Nil))))));
    println!("Linked list: {:?}", list);
}`
        },
        "Shared Ownership with Rc<T>": {
            explanation: "Rc<T> (Reference Counted smart pointer) enables multiple owners of the same immutable Heap data within a single thread.",
            code: `use std::rc::Rc;

fn main() {
    let shared = Rc::new(String::from("Config v1"));
    println!("count after creation = {}", Rc::strong_count(&shared));

    let owner_a = Rc::clone(&shared);
    let owner_b = Rc::clone(&shared);
    println!("count with 3 owners = {}", Rc::strong_count(&shared));
    println!("a={}, b={}", owner_a, owner_b);
}`
        },
        "Interior Mutability with RefCell<T>": {
            explanation: "RefCell<T> enforces Rust's borrowing rules at runtime instead of compile time, allowing mutation even through an immutable binding or Rc.",
            code: `use std::cell::RefCell;

fn main() {
    let log = RefCell::new(vec![10, 20]);
    log.borrow_mut().push(30);
    log.borrow_mut().push(40);

    println!("RefCell contents: {:?}", log.borrow());
}`
        }
    },

    "5. Vectors, Arrays & Slices": {
        "Fixed-Size Stack Array": {
            explanation: "Arrays ([T; N]) have a fixed compile-time length and live directly on the Stack—shown as contiguous indexed cells in the Stack panel.",
            code: `fn main() {
    let temps: [i32; 5] = [22, 24, 21, 25, 23];
    let mut sum = 0;
    for t in temps {
        sum += t;
    }
    println!("temps={:?}, avg={}", temps, sum / 5);
}`
        },
        "Dynamic Vec<T> Growth on Heap": {
            explanation: "Vec<T> keeps (ptr, len, cap) on the Stack and stores elements contiguously on the Heap. Step line-by-line to watch the Heap cells grow on each push!",
            code: `fn main() {
    let mut v: Vec<i32> = Vec::new();
    v.push(10);
    v.push(20);
    v.push(30);
    v.push(40);

    println!("v = {:?}, len = {}, cap = {}", v, v.len(), v.capacity());
}`
        },
        "Vector Indexing & Safe get()": {
            explanation: "Indexing v[i] panics if out of bounds, whereas v.get(i) returns Option<&T> so you can handle missing indices safely.",
            code: `fn main() {
    let nums = vec![100, 200, 300];
    println!("Direct index [1] = {}", nums[1]);

    match nums.get(5) {
        Some(val) => println!("Index 5 = {}", val),
        None => println!("Index 5 is out of bounds (handled safely!)"),
    }
}`
        },
        "Array & Vector Slices (&[T])": {
            explanation: "A slice &[T] is a zero-copy fat pointer (ptr + len) borrowing a contiguous sub-range of an Array or Vec without allocating new heap memory.",
            code: `fn sum_slice(slice: &[i32]) -> i32 {
    let mut total = 0;
    for &n in slice {
        total += n;
    }
    total
}

fn main() {
    let data = vec![1, 2, 3, 4, 5, 6];
    let middle = &data[1..5];
    println!("middle = {:?}, sum = {}", middle, sum_slice(middle));
}`
        },
        "Mutating Vector Elements In-Place": {
            explanation: "Iterating with 'for x in &mut v' yields mutable references to each heap element, modifying the Vec directly in place.",
            code: `fn main() {
    let mut values = vec![2, 4, 6, 8];
    for val in &mut values {
        *val *= 10;
    }
    println!("Scaled values: {:?}", values);
}`
        }
    },

    "6. Strings & Text": {
        "String vs &str": {
            explanation: "String is an owned, growable UTF-8 buffer on the Heap. &str is an immutable borrowed slice pointing into static binary memory or a String.",
            code: `fn main() {
    let literal: &str = "static text";
    let mut owned = String::from("heap text");
    owned.push_str(" + appended");

    let slice: &str = &owned[0..4];
    println!("literal='{}' | owned='{}' | slice='{}'", literal, owned, slice);
}`
        },
        "String Formatting & Concatenation": {
            explanation: "format! builds a new owned String without moving its inputs, whereas the '+' operator consumes the left-hand String.",
            code: `fn main() {
    let first = String::from("Apt");
    let second = String::from("Computing");
    let full = format!("{} {} Labs", first, second);

    println!("full = {}", full);
    println!("originals still valid: {} & {}", first, second);
}`
        },
        "First Word Slice Finder": {
            explanation: "Returning a &str tied to the input &str avoids heap allocation and guarantees at compile time that the input cannot be mutated while the slice is used.",
            code: `fn first_word(s: &str) -> &str {
    for (i, byte) in s.bytes().enumerate() {
        if byte == b' ' {
            return &s[..i];
        }
    }
    s
}

fn main() {
    let sentence = String::from("Rust prevents memory bugs");
    let word = first_word(&sentence);
    println!("First word: '{}'", word);
}`
        },
        "Iterating Characters & Bytes": {
            explanation: "Rust strings are UTF-8 encoded, so direct indexing s[0] is forbidden. Use .chars() for Unicode scalar values or .bytes() for raw UTF-8 bytes.",
            code: `fn main() {
    let text = String::from("Rust!");
    print!("Chars: ");
    for ch in text.chars() {
        print!("[{}] ", ch);
    }
    println!("\\nByte length: {}", text.len());
}`
        },
        "Parsing Numbers from Strings": {
            explanation: "str::parse::<T>() returns a Result so malformed user input is caught cleanly without crashing.",
            code: `fn main() {
    let inputs = ["42", "100", "abc"];
    for item in inputs {
        match item.parse::<i32>() {
            Ok(n) => println!("Parsed '{}' -> {}", item, n),
            Err(_) => println!("Could not parse '{}' as i32", item),
        }
    }
}`
        }
    },

    "7. Structs & Methods": {
        "Struct Definition & Field Access": {
            explanation: "Structs group related fields together. Mutability applies to the entire struct binding—mark the variable 'mut' to update fields.",
            code: `#[derive(Debug)]
struct SensorReading {
    id: u32,
    temp_c: f64,
    active: bool,
}

fn main() {
    let mut reading = SensorReading {
        id: 101,
        temp_c: 26.5,
        active: true,
    };
    reading.temp_c = 27.8;
    println!("{:?}", reading);
}`
        },
        "Methods & Associated Constructors": {
            explanation: "impl blocks attach constructors (no self) and methods (&self for read, &mut self for modify, self to consume) to a struct.",
            code: `struct Rectangle {
    width: u32,
    height: u32,
}

impl Rectangle {
    fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
    fn area(&self) -> u32 {
        self.width * self.height
    }
    fn scale(&mut self, factor: u32) {
        self.width *= factor;
        self.height *= factor;
    }
}

fn main() {
    let mut rect = Rectangle::new(4, 6);
    println!("Initial area = {}", rect.area());
    rect.scale(2);
    println!("Scaled area = {}", rect.area());
}`
        },
        "Struct Update Syntax": {
            explanation: "Struct update syntax (..base) copies remaining fields from another instance. Copy fields are duplicated; non-Copy fields like String are moved.",
            code: `#[derive(Debug)]
struct User {
    name: String,
    age: u32,
    active: bool,
}

fn main() {
    let u1 = User { name: String::from("Asha"), age: 25, active: true };
    let u2 = User { name: String::from("Ravi"), ..u1 };
    println!("u1 still valid: {:?}\\nu2: {:?}", u1, u2);
}`
        },
        "Tuple Structs & Newtype Pattern": {
            explanation: "Tuple structs create distinct zero-cost nominal types so you cannot accidentally mix units like Meters and Milliseconds.",
            code: `struct Meters(f64);
struct Seconds(f64);

fn speed(dist: Meters, time: Seconds) -> f64 {
    dist.0 / time.0
}

fn main() {
    let d = Meters(100.0);
    let t = Seconds(9.58);
    println!("Speed = {:.2} m/s", speed(d, t));
}`
        },
        "Consuming Method (self by Value)": {
            explanation: "A method taking 'self' (without &) takes ownership of the struct—ideal for builder patterns or irreversible state transitions.",
            code: `struct Packet {
    payload: String,
}

impl Packet {
    fn transmit(self) -> usize {
        println!("Transmitting: {}", self.payload);
        self.payload.len()
    }
}

fn main() {
    let pkt = Packet { payload: String::from("CAN_FRAME_0x120") };
    let sent = pkt.transmit(); // pkt is consumed here
    println!("Bytes sent: {}", sent);
}`
        }
    },

    "8. Enums & Pattern Matching": {
        "Algebraic Enums with Payloads": {
            explanation: "Rust enums are tagged unions: each variant can carry different data types, eliminating null flags and invalid states.",
            code: `enum Command {
    Quit,
    Move { x: i32, y: i32 },
    Write(String),
}

fn handle(cmd: Command) {
    match cmd {
        Command::Quit => println!("Shutting down"),
        Command::Move { x, y } => println!("Move to ({}, {})", x, y),
        Command::Write(msg) => println!("Message: {}", msg),
    }
}

fn main() {
    handle(Command::Move { x: 10, y: -5 });
    handle(Command::Write(String::from("System OK")));
    handle(Command::Quit);
}`
        },
        "Exhaustive Match & Ranges": {
            explanation: "match must handle every possible case at compile time, supporting inclusive ranges (..=), multiple patterns (|), and destructuring.",
            code: `fn classify_temp(c: i32) -> &'static str {
    match c {
        ..=0 => "Freezing",
        1..=20 => "Cool",
        21..=32 => "Comfortable",
        33..=45 => "Hot",
        _ => "Extreme",
    }
}

fn main() {
    for t in [-5, 18, 27, 40] {
        println!("{} C -> {}", t, classify_temp(t));
    }
}`
        },
        "Match Guards": {
            explanation: "A match guard adds an extra 'if' condition to a pattern arm for expressive, readable branching.",
            code: `fn main() {
    let values = [Some(4), Some(9), Some(-2), None];
    for v in values {
        match v {
            Some(n) if n > 0 && n % 2 == 0 => println!("Positive even: {}", n),
            Some(n) if n > 0 => println!("Positive odd: {}", n),
            Some(n) => println!("Non-positive: {}", n),
            None => println!("Missing value"),
        }
    }
}`
        },
        "if let & while let": {
            explanation: "Use 'if let' or 'while let' when you only care about one enum variant and want concise code without a full match block.",
            code: `fn main() {
    let mut stack = vec![1, 2, 3];
    while let Some(top) = stack.pop() {
        println!("Popped: {}", top);
    }

    let config = Some(8080);
    if let Some(port) = config {
        println!("Listening on port {}", port);
    }
}`
        },
        "Finite State Machine with Enum": {
            explanation: "Enums + match make embedded and protocol state machines clean, type-safe, and impossible to put in illegal states.",
            code: `#[derive(Debug)]
enum Light {
    Red,
    Green,
    Yellow,
}

impl Light {
    fn next(self) -> Self {
        match self {
            Light::Red => Light::Green,
            Light::Green => Light::Yellow,
            Light::Yellow => Light::Red,
        }
    }
}

fn main() {
    let mut state = Light::Red;
    for step in 1..=4 {
        println!("Step {}: {:?}", step, state);
        state = state.next();
    }
}`
        }
    },

    "9. Error Handling (Option & Result)": {
        "Option<T> Instead of Null": {
            explanation: "Rust has no null pointer. Option<T> forces you to explicitly handle Some(value) and None before using the value.",
            code: `fn find_even(nums: &[i32]) -> Option<i32> {
    for &n in nums {
        if n % 2 == 0 {
            return Some(n);
        }
    }
    None
}

fn main() {
    let a = [1, 3, 5, 8, 9];
    let b = [1, 3, 5];
    println!("First even in a: {:?}", find_even(&a));
    println!("First even in b: {:?}", find_even(&b));
}`
        },
        "Result<T, E> for Recoverable Errors": {
            explanation: "Functions that can fail return Result<T, E>. Callers pattern-match Ok(val) vs Err(err) without hidden exceptions.",
            code: `fn divide(a: f64, b: f64) -> Result<f64, String> {
    if b == 0.0 {
        Err(String::from("Division by zero"))
    } else {
        Ok(a / b)
    }
}

fn main() {
    println!("10 / 2 = {:?}", divide(10.0, 2.0));
    println!("10 / 0 = {:?}", divide(10.0, 0.0));
}`
        },
        "Propagating Errors with ?": {
            explanation: "The '?' operator unwraps Ok(v) or immediately returns Err(e) from the enclosing function, keeping error-handling pipelines clean.",
            code: `fn parse_and_double(s: &str) -> Result<i32, std::num::ParseIntError> {
    let n: i32 = s.trim().parse()?;
    Ok(n * 2)
}

fn main() {
    println!("'21' -> {:?}", parse_and_double(" 21 "));
    println!("'xyz' -> {:?}", parse_and_double("xyz"));
}`
        },
        "Custom Error Enum": {
            explanation: "Defining a domain-specific Error enum lets callers distinguish exact failure causes in systems and firmware code.",
            code: `#[derive(Debug)]
enum SensorError {
    Disconnected,
    OutOfRange(i32),
}

fn read_sensor(val: i32, online: bool) -> Result<i32, SensorError> {
    if !online { return Err(SensorError::Disconnected); }
    if val < -40 || val > 125 { return Err(SensorError::OutOfRange(val)); }
    Ok(val)
}

fn main() {
    println!("{:?}", read_sensor(25, true));
    println!("{:?}", read_sensor(200, true));
    println!("{:?}", read_sensor(25, false));
}`
        },
        "Option & Result Combinators": {
            explanation: "Combinators like .map(), .and_then(), and .unwrap_or() transform values functionally without nested match blocks.",
            code: `fn main() {
    let maybe_port: Option<&str> = Some("8008");
    let port: u16 = maybe_port
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(80);

    let fallback: i32 = None.map(|x: i32| x * 2).unwrap_or(99);
    println!("port = {}, fallback = {}", port, fallback);
}`
        }
    },

    "10. Traits, Generics & Lifetimes": {
        "Generic Function with Trait Bounds": {
            explanation: "Generics are monomorphized at compile time—zero runtime cost! Trait bounds like PartialOrd restrict T to types supporting comparison.",
            code: `fn largest<T: PartialOrd>(list: &[T]) -> &T {
    let mut best = &list[0];
    for item in list {
        if item > best {
            best = item;
        }
    }
    best
}

fn main() {
    let nums = [34, 50, 25, 100, 65];
    let chars = ['r', 'u', 's', 't'];
    println!("Largest num: {}", largest(&nums));
    println!("Largest char: {}", largest(&chars));
}`
        },
        "Custom Trait & Implementation": {
            explanation: "Traits define shared behavior (like interfaces) without inheritance hierarchies and can be implemented for any struct or enum.",
            code: `trait Summarize {
    fn summary(&self) -> String;
}

struct Article { title: String, author: String }

impl Summarize for Article {
    fn summary(&self) -> String {
        format!("'{}' by {}", self.title, self.author)
    }
}

fn main() {
    let a = Article {
        title: String::from("Bare-Metal STM32"),
        author: String::from("Kamal"),
    };
    println!("{}", a.summary());
}`
        },
        "Implementing fmt::Display": {
            explanation: "Implementing std::fmt::Display lets your custom types print cleanly with '{}' inside println! and format!.",
            code: `use std::fmt;

struct Version { major: u8, minor: u8, patch: u8 }

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn main() {
    let ver = Version { major: 2, minor: 4, patch: 1 };
    println!("Firmware release: {}", ver);
}`
        },
        "Explicit Lifetime Annotations ('a)": {
            explanation: "Lifetime 'a tells the borrow checker that the returned reference stays valid as long as BOTH input slices stay alive—preventing dangling pointers.",
            code: `fn longest<'a>(x: &'a str, y: &'a str) -> &'a str {
    if x.len() >= y.len() { x } else { y }
}

fn main() {
    let s1 = String::from("embedded");
    let s2 = "rust";
    let res = longest(s1.as_str(), s2);
    println!("Longest string: {}", res);
}`
        },
        "Generic Structs (Point<T, U>)": {
            explanation: "Generic structs can combine multiple independent type parameters while keeping strong compile-time type safety.",
            code: `#[derive(Debug)]
struct Pair<T, U> {
    key: T,
    value: U,
}

fn main() {
    let p1 = Pair { key: "baud_rate", value: 115200 };
    let p2 = Pair { key: 1, value: String::from("GPIOA") };
    println!("{:?}\\n{:?}", p1, p2);
}`
        }
    },

    "11. Closures, Iterators, HashMap & Concurrency": {
        "Closures Capturing Environment": {
            explanation: "Closures automatically capture surrounding variables by immutable ref, mutable ref, or move—depending on how the closure body uses them.",
            code: `fn main() {
    let factor = 3;
    let multiply = |n: i32| n * factor; // Borrows 'factor' immutably

    let mut total = 0;
    let mut add_to_total = |n: i32| total += n; // Borrows 'total' mutably
    add_to_total(multiply(4));
    add_to_total(multiply(5));

    println!("Total = {}", total);
}`
        },
        "Zero-Cost Iterator Pipeline": {
            explanation: "Iterators are lazy and compile down to tight loops with no intermediate allocations when chained via filter, map, and sum/collect.",
            code: `fn main() {
    let nums = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let squared_evens: Vec<i32> = nums
        .iter()
        .filter(|&&n| n % 2 == 0)
        .map(|&n| n * n)
        .collect();

    let total: i32 = squared_evens.iter().sum();
    println!("Squared evens: {:?}, sum = {}", squared_evens, total);
}`
        },
        "HashMap Word Counter": {
            explanation: "HashMap stores key-value pairs on the Heap. The .entry(k).or_insert(0) API updates counts cleanly with a single hash lookup.",
            code: `use std::collections::HashMap;

fn main() {
    let text = "rust is fast and rust is safe";
    let mut counts: HashMap<&str, u32> = HashMap::new();

    for word in text.split_whitespace() {
        *counts.entry(word).or_insert(0) += 1;
    }

    let mut pairs: Vec<_> = counts.into_iter().collect();
    pairs.sort_by_key(|&(k, _)| k);
    for (word, count) in pairs {
        println!("{}: {}", word, count);
    }
}`
        },
        "Message Passing with mpsc Channels": {
            explanation: "Rust channels transfer ownership across threads safely: once tx.send(val) sends a String, the sender can no longer mutate it (zero data races).",
            code: `use std::sync::mpsc;
use std::thread;

fn main() {
    let (tx, rx) = mpsc::channel();

    thread::spawn(move || {
        let msgs = vec!["sensor_ok", "temp=24C", "done"];
        for m in msgs {
            tx.send(String::from(m)).unwrap();
        }
    });

    for received in rx {
        println!("Received: {}", received);
    }
}`
        },
        "Shared State with Arc<Mutex<T>>": {
            explanation: "Arc provides atomic thread-safe reference counting and Mutex enforces exclusive locking—Rust won't even compile unsynchronized shared mutation across threads.",
            code: `use std::sync::{Arc, Mutex};
use std::thread;

fn main() {
    let counter = Arc::new(Mutex::new(0));
    let mut handles = vec![];

    for _ in 0..4 {
        let c = Arc::clone(&counter);
        handles.push(thread::spawn(move || {
            let mut num = c.lock().unwrap();
            *num += 10;
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    println!("Final counter = {}", *counter.lock().unwrap());
}`
        }
    },

    "12. Threads & Mutex": {
        "Spawning Multiple Threads & Joining": {
            explanation: "thread::spawn launches OS threads that execute concurrently and return JoinHandles. Calling handle.join() waits for each thread and retrieves its return value.",
            code: `use std::thread;

fn main() {
    let mut handles = Vec::new();

    for id in 1..=4 {
        let handle = thread::spawn(move || {
            let result = id * id;
            println!("Worker {} computed {}", id, result);
            result
        });
        handles.push(handle);
    }

    let mut total = 0;
    for h in handles {
        total += h.join().unwrap();
    }
    println!("Sum of squares from all threads = {}", total);
}`
        },
        "Moving Ownership into a Thread (move)": {
            explanation: "A spawned thread may outlive the current stack frame, so the 'move' keyword transfers ownership of heap values like Vec and String safely into the thread.",
            code: `use std::thread;

fn main() {
    let payload = vec![10, 20, 30, 40];
    let label = String::from("SensorBatch");

    let worker = thread::spawn(move || {
        let sum: i32 = payload.iter().sum();
        println!("{} processed {:?} -> sum = {}", label, payload, sum);
        sum
    });

    let result = worker.join().unwrap();
    println!("Main received result: {}", result);
}`
        },
        "Scoped Threads Borrowing Stack Data": {
            explanation: "std::thread::scope guarantees all scoped threads finish before the scope exits, letting threads safely borrow local stack data without Arc or 'static.",
            code: `use std::thread;

fn main() {
    let readings = [12, 18, 25, 30, 40];

    thread::scope(|s| {
        s.spawn(|| {
            let sum: i32 = readings.iter().sum();
            println!("Thread A sum = {}", sum);
        });
        s.spawn(|| {
            let max = readings.iter().max().unwrap();
            println!("Thread B max = {}", max);
        });
    });

    println!("All scoped threads done; readings still owned: {:?}", readings);
}`
        },
        "Mutex<T> RAII Locking & Auto-Unlock": {
            explanation: "Mutex<T> wraps the protected data itself. Calling .lock() returns a MutexGuard smart pointer that automatically unlocks when it drops at scope end.",
            code: `use std::sync::Mutex;

fn main() {
    let shared_value = Mutex::new(String::from("Initial"));

    {
        let mut guard = shared_value.lock().unwrap();
        guard.push_str(" -> Updated inside lock");
        println!("Inside lock: {}", *guard);
    } // MutexGuard drops here and automatically unlocks!

    println!("After unlock: {}", shared_value.lock().unwrap());
}`
        },
        "Arc<Mutex<Vec<T>>> Shared Task Collector": {
            explanation: "Combining Arc (shared ownership across threads) with Mutex (exclusive mutable access) lets multiple worker threads safely append results into one shared Heap Vec.",
            code: `use std::sync::{Arc, Mutex};
use std::thread;

fn main() {
    let results = Arc::new(Mutex::new(Vec::<String>::new()));
    let mut handles = Vec::new();

    for worker_id in 1..=3 {
        let shared_vec = Arc::clone(&results);
        handles.push(thread::spawn(move || {
            let msg = format!("Worker-{} OK", worker_id);
            shared_vec.lock().unwrap().push(msg);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let mut collected = results.lock().unwrap();
    collected.sort();
    println!("Collected results: {:?}", *collected);
}`
        }
    },

    "13. Messages & Synchronization": {
        "Multi-Producer Channel (mpsc Clone)": {
            explanation: "mpsc stands for Multiple Producer, Single Consumer. Clone the Sender (tx.clone()) for each worker thread while the main thread receives all messages in one loop.",
            code: `use std::sync::mpsc;
use std::thread;

fn main() {
    let (tx, rx) = mpsc::channel();

    for id in 1..=3 {
        let tx_worker = tx.clone();
        thread::spawn(move || {
            tx_worker.send(format!("Alert from node {}", id)).unwrap();
        });
    }
    drop(tx); // Close original sender so rx iterator terminates cleanly

    let mut messages: Vec<String> = rx.iter().collect();
    messages.sort();
    for m in messages {
        println!("Main received: {}", m);
    }
}`
        },
        "Typed Enum Messages Over Channels": {
            explanation: "Sending a custom enum over an mpsc channel creates a type-safe actor/command protocol between threads with zero serialization overhead.",
            code: `use std::sync::mpsc;
use std::thread;

enum TelemetryMsg {
    Temperature(f32),
    Status(String),
    Shutdown,
}

fn main() {
    let (tx, rx) = mpsc::channel();

    thread::spawn(move || {
        tx.send(TelemetryMsg::Status(String::from("Booted"))).unwrap();
        tx.send(TelemetryMsg::Temperature(26.4)).unwrap();
        tx.send(TelemetryMsg::Temperature(27.1)).unwrap();
        tx.send(TelemetryMsg::Shutdown).unwrap();
    });

    for msg in rx {
        match msg {
            TelemetryMsg::Status(s) => println!("[STATUS] {}", s),
            TelemetryMsg::Temperature(t) => println!("[TEMP] {:.1} C", t),
            TelemetryMsg::Shutdown => {
                println!("[SYSTEM] Graceful shutdown received.");
                break;
            }
        }
    }
}`
        },
        "Bounded Sync Channel (Backpressure)": {
            explanation: "mpsc::sync_channel(capacity) bounds the queue size on the Heap. Producers block once the buffer is full, preventing unbounded memory growth.",
            code: `use std::sync::mpsc;
use std::thread;

fn main() {
    let (tx, rx) = mpsc::sync_channel(2);

    let producer = thread::spawn(move || {
        for job in 1..=5 {
            println!("Sending job {}", job);
            tx.send(job * 10).unwrap();
        }
    });

    for val in rx {
        println!("Processed job value: {}", val);
    }
    producer.join().unwrap();
}`
        },
        "Worker Pool with Request & Reply Channels": {
            explanation: "Pairing a job channel with a result channel builds a clean concurrent pipeline without sharing mutable memory directly.",
            code: `use std::sync::mpsc;
use std::thread;

fn main() {
    let (job_tx, job_rx) = mpsc::channel::<i32>();
    let (res_tx, res_rx) = mpsc::channel::<(i32, i32)>();

    let worker = thread::spawn(move || {
        for n in job_rx {
            res_tx.send((n, n * n)).unwrap();
        }
    });

    for n in 1..=4 {
        job_tx.send(n).unwrap();
    }
    drop(job_tx);

    for (input, squared) in res_rx {
        println!("{}^2 = {}", input, squared);
    }
    worker.join().unwrap();
}`
        },
        "Barrier & Condvar Thread Synchronization": {
            explanation: "Barrier synchronizes multiple threads at a checkpoint, and Condvar lets a thread sleep cleanly until another thread signals a state change under a Mutex.",
            code: `use std::sync::{Arc, Condvar, Mutex};
use std::thread;

fn main() {
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    let pair_worker = Arc::clone(&pair);

    let producer = thread::spawn(move || {
        let (lock, cvar) = &*pair_worker;
        let mut ready = lock.lock().unwrap();
        *ready = true;
        println!("Worker: data ready, notifying main thread!");
        cvar.notify_one();
    });

    let (lock, cvar) = &*pair;
    let mut ready = lock.lock().unwrap();
    while !*ready {
        ready = cvar.wait(ready).unwrap();
    }
    println!("Main: woke up — ready = {}", *ready);
    producer.join().unwrap();
}`
        }
    },

    "14. Sockets & Networking": {
        "TCP Echo Server & Client (Localhost)": {
            explanation: "Spawns a real std::net::TcpListener bound to 127.0.0.1:0 (OS-assigned free port), connects a TcpStream client, exchanges a message, and verifies the echoed reply.",
            code: `use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

fn main() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    println!("TCP Server listening on {}", addr);

    let server = thread::spawn(move || {
        let (mut stream, peer) = listener.accept().unwrap();
        let mut buf = [0u8; 64];
        let n = stream.read(&mut buf).unwrap();
        let received = String::from_utf8_lossy(&buf[..n]);
        println!("Server received from {}: {}", peer, received);
        let reply = format!("ECHO: {}", received);
        stream.write_all(reply.as_bytes()).unwrap();
    });

    let mut client = TcpStream::connect(addr).unwrap();
    client.write_all(b"Hello from Rust TCP client!").unwrap();

    let mut reply_buf = [0u8; 64];
    let n = client.read(&mut reply_buf).unwrap();
    println!("Client got -> {}", String::from_utf8_lossy(&reply_buf[..n]));
    server.join().unwrap();
}`
        },
        "Line-Based TCP Protocol (BufReader)": {
            explanation: "Wrapping TcpStream in BufReader enables clean line-by-line protocol parsing (read_line) for request/response commands over TCP sockets.",
            code: `use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

fn main() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        while reader.read_line(&mut line).unwrap() > 0 {
            let cmd = line.trim();
            let resp = match cmd {
                "PING" => "PONG\\n",
                "VERSION" => "ACL-RUST-1.0\\n",
                _ => "UNKNOWN\\n",
            };
            stream.write_all(resp.as_bytes()).unwrap();
            line.clear();
        }
    });

    let mut client = TcpStream::connect(addr).unwrap();
    let mut reader = BufReader::new(client.try_clone().unwrap());
    for cmd in ["PING", "VERSION"] {
        writeln!(client, "{}", cmd).unwrap();
        let mut reply = String::new();
        reader.read_line(&mut reply).unwrap();
        println!("{} -> {}", cmd, reply.trim());
    }
    drop(reader);
    drop(client);
    server.join().unwrap();
}`
        },
        "Concurrent Multi-Client TCP Server": {
            explanation: "Demonstrates handling multiple simultaneous TCP clients by spawning a dedicated thread per accepted socket connection.",
            code: `use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

fn main() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server = thread::spawn(move || {
        let mut handlers = Vec::new();
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().unwrap();
            handlers.push(thread::spawn(move || {
                let mut buf = [0u8; 64];
                let n = stream.read(&mut buf).unwrap();
                let msg = String::from_utf8_lossy(&buf[..n]).to_uppercase();
                stream.write_all(msg.as_bytes()).unwrap();
            }));
        }
        for h in handlers { h.join().unwrap(); }
    });

    for id in 1..=3 {
        let mut c = TcpStream::connect(addr).unwrap();
        let req = format!("client-{} hello", id);
        c.write_all(req.as_bytes()).unwrap();
        let mut resp = [0u8; 64];
        let n = c.read(&mut resp).unwrap();
        println!("Client {} reply: {}", id, String::from_utf8_lossy(&resp[..n]));
    }
    server.join().unwrap();
}`
        },
        "UDP Datagram Socket Send & Receive": {
            explanation: "UdpSocket sends connectionless datagrams with send_to() and receives them with recv_from()—widely used for telemetry, IoT sensors, and real-time packets.",
            code: `use std::net::UdpSocket;
use std::thread;

fn main() {
    let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
    let recv_addr = receiver.local_addr().unwrap();

    let server = thread::spawn(move || {
        let mut buf = [0u8; 128];
        let (size, src) = receiver.recv_from(&mut buf).unwrap();
        let payload = String::from_utf8_lossy(&buf[..size]);
        println!("UDP Server got '{}' from {}", payload, src);
        receiver.send_to(b"ACK:PACKET_OK", src).unwrap();
    });

    let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
    sender.send_to(b"TELEMETRY:TEMP=25.4", recv_addr).unwrap();

    let mut ack = [0u8; 64];
    let (n, _) = sender.recv_from(&mut ack).unwrap();
    println!("UDP Client received: {}", String::from_utf8_lossy(&ack[..n]));
    server.join().unwrap();
}`
        },
        "SocketAddr & IP Address Parsing": {
            explanation: "std::net::SocketAddr and IpAddr safely parse and validate IPv4/IPv6 network endpoints without unsafe C struct casting.",
            code: `use std::net::{IpAddr, Ipv4Addr, SocketAddr};

fn main() {
    let addr: SocketAddr = "127.0.0.1:8080".parse().unwrap();
    let v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)), 502);

    println!("Parsed addr: {} (ip={}, port={}, loopback={})",
        addr, addr.ip(), addr.port(), addr.ip().is_loopback());
    println!("Device addr: {} (is_ipv4={})", v4, v4.is_ipv4());
}`
        }
    }
};

function getExampleCategories() {
    return Object.keys(RUST_EXAMPLES);
}

function getExamplesByCategory(category) {
    return RUST_EXAMPLES[category] || {};
}

function getExampleEntry(category, name) {
    const cat = RUST_EXAMPLES[category];
    if (!cat || !cat[name]) return null;
    const raw = cat[name];
    if (typeof raw === 'string') {
        return { category, name, code: raw, explanation: '' };
    }
    return {
        category,
        name,
        code: raw.code || '',
        explanation: raw.explanation || '',
    };
}

function getAllExamplesFlat() {
    const list = [];
    for (const [category, items] of Object.entries(RUST_EXAMPLES)) {
        for (const name of Object.keys(items)) {
            const entry = getExampleEntry(category, name);
            if (entry) list.push(entry);
        }
    }
    return list;
}

function getTotalExamplesCount() {
    return getAllExamplesFlat().length;
}

window.RUST_EXAMPLES = RUST_EXAMPLES;
window.getExampleCategories = getExampleCategories;
window.getExamplesByCategory = getExamplesByCategory;
window.getExampleEntry = getExampleEntry;
window.getAllExamplesFlat = getAllExamplesFlat;
window.getTotalExamplesCount = getTotalExamplesCount;
