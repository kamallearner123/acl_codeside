from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.conf import settings
from django.core.cache import cache
from django.core.exceptions import ValidationError
from django.core.mail import send_mail
from django.core.validators import validate_email
from django.utils import timezone
import json
import logging
from .models import CodeExecution, ToolFeedback
from .services.rust_executor import RustExecutor
from .services.rust_step_tracer import RustStepTracer
from .services.miri_parser import MiriParser
from .services.python_executor import PythonExecutor
from .services.cpp_executor import CPPExecutor


def get_dsa_problems():
    """Return a curated list of DSA problems with basic metadata."""
    problems = [
        {"title": "Reverse a linked list (iterative & recursive)",
         "description": "Reverse singly linked list using iterative and recursive approaches.",
         "snippet": "# see codes.python for implementation",
         "example": "Use when you need to reverse order of a playlist or undo a sequence of operations."},

        {"title": "Maximum sum subarray (Kadane's)",
         "description": "Linear time algorithm to find max contiguous subarray sum.",
         "snippet": "# see codes.python for implementation",
         "example": "Detect best performing time window (sales, metrics) over a timeline."},

        {"title": "Binary search on a sorted array",
         "description": "Classic O(log n) search on sorted arrays.",
         "snippet": "# see codes.python for implementation",
         "example": "Find timestamps or ids quickly in sorted logs or indices."},

        {"title": "Fibonacci generator",
         "description": "Yield Fibonacci sequence lazily using generators.",
         "snippet": "# see codes.python for implementation",
         "example": "Stream large Fibonacci sequences without storing all values in memory."},

        {"title": "Check balanced parentheses",
         "description": "Use a stack to validate matching pairs for (), {}, [].",
         "snippet": "# see codes.python for implementation",
         "example": "Validate user-submitted expressions or check code formatting in editors."},
    ]

    # Attach generated language snippets
    for p in problems:
        if 'codes' not in p:
            p['codes'] = generate_language_snippets(p)

    return problems


def generate_language_snippets(problem):
    """Generate simple python/cpp/rust snippets for a problem title."""
    title = problem.get('title','').lower()
    codes = {'python': '', 'cpp': '', 'rust': ''}
    if 'reverse a linked list' in title:
        codes['python'] = '''class Node:
    def __init__(self, val, next=None):
        self.val = val
        self.next = next

def reverse(head):
    prev = None
    cur = head
    while cur:
        nxt = cur.next
        cur.next = prev
        prev = cur
        cur = nxt
    return prev
'''
        codes['cpp'] = '''#include <bits/stdc++.h>
using namespace std;
struct Node{int val; Node* next;};
Node* reverse(Node* head){ Node* prev=nullptr; Node* cur=head; while(cur){ Node* nxt=cur->next; cur->next=prev; prev=cur; cur=nxt; } return prev; }
'''
        codes['rust'] = '''// Placeholder: implement linked list reverse using Option<Box<Node>> in Rust
fn main(){ println!("See Python/C++ implementations and port to Rust."); }
'''

    elif 'kadane' in title or 'maximum sum subarray' in title:
        codes['python'] = '''def kadane(a):
    max_ending = 0
    max_so_far = float('-inf')
    for x in a:
        max_ending = max(x, max_ending + x)
        max_so_far = max(max_so_far, max_ending)
    return max_so_far

print(kadane([1,-2,3,4,-1,2]))
'''
        codes['cpp'] = '''#include <bits/stdc++.h>
using namespace std;
int kadane(vector<int>& a){ int max_ending=0, max_sofar=INT_MIN; for(int x: a){ max_ending = max(x, max_ending + x); max_sofar = max(max_sofar, max_ending);} return max_sofar; }
int main(){ vector<int> a={1,-2,3,4,-1,2}; cout<<kadane(a)<<"\n"; }
'''
        codes['rust'] = '''fn kadane(a: &[i64]) -> i64{ let mut max_ending=0i64; let mut max_sofar=i64::MIN; for &x in a{ max_ending = std::cmp::max(x, max_ending + x); max_sofar = std::cmp::max(max_sofar, max_ending);} max_sofar }
fn main(){ let a=[1, -2, 3, 4, -1, 2]; println!("{}", kadane(&a)); }
'''

    elif 'binary search' in title:
        codes['python'] = '''def binary_search(a, x):
    l, r = 0, len(a)-1
    while l<=r:
        m=(l+r)//2
        if a[m]==x:
            return m
        if a[m]<x:
            l=m+1
        else:
            r=m-1
    return -1

print(binary_search([1,2,3,4,5], 4))
'''
        codes['cpp'] = '''#include <bits/stdc++.h>
using namespace std; int bs(vector<int>& a,int x){ int l=0,r=a.size()-1; while(l<=r){ int m=(l+r)/2; if(a[m]==x) return m; if(a[m]<x) l=m+1; else r=m-1;} return -1;} int main(){ vector<int> a={1,2,3,4,5}; cout<<bs(a,4)<<"\n"; }
'''
        codes['rust'] = '''fn binary_search(a: &[i32], x:i32)->i32{ let mut l=0i32; let mut r=(a.len() as i32)-1; while l<=r{ let m=((l+r)/2) as usize; if a[m]==x { return m as i32;} if a[m]<x { l=(m as i32)+1;} else { r=(m as i32)-1;} } -1 }
fn main(){ let a=[1,2,3,4,5]; println!("{}", binary_search(&a,4)); }
'''

    elif 'fibonacci' in title or 'fib' in title:
        codes['python'] = '''def fib():
    a,b=0,1
    while True:
        yield a
        a,b=b,a+b

g= fib()
for _ in range(10): print(next(g))
'''
        codes['cpp'] = '''#include <bits/stdc++.h>
using namespace std;int main(){ long long a=0,b=1; for(int i=0;i<10;i++){ cout<<a<<"\n"; long long t=b; b=a+b; a=t;} }
'''
        codes['rust'] = '''fn main(){ let mut a=0i128; let mut b=1i128; for _ in 0..10{ println!("{}", a); let t=b; b=a+b; a=t;} }
'''

    else:
        snippet = problem.get('snippet','')
        codes['python'] = f"# Placeholder Python snippet for: {problem.get('title')}\nprint(\"{problem.get('example','')[:200]}\")\n"
        codes['cpp'] = f"// Placeholder C++ snippet for: {problem.get('title')}\n#include <iostream>\nint main(){{ std::cout<<\"See description: {problem.get('example','')[:200]}\"<<std::endl; return 0; }}\n"
        codes['rust'] = f"// Placeholder Rust snippet for: {problem.get('title')}\nfn main(){{ println!(\"See description: {problem.get('example','')[:200]}\"); }}\n"

    return codes


def dsa_practice(request):
    """Render the DSA practice landing page"""
    problems = get_dsa_problems()
    return render(request, 'debugger/dsa_practice.html', {'problems': problems})


def dsa_problem(request, idx: int):
    """Render a single DSA problem page by index."""
    problems = get_dsa_problems()
    try:
        problem = problems[idx]
    except Exception:
        # Index out of range -> 404
        from django.http import Http404

        raise Http404("Problem not found")

    # Compute prev/next indices for navigation
    prev_idx = idx - 1 if idx - 1 >= 0 else None
    next_idx = idx + 1 if idx + 1 < len(problems) else None

    return render(
        request,
        'debugger/dsa_problem.html',
        {
            'problem': problem,
            'index': idx,
            'prev_idx': prev_idx,
            'next_idx': next_idx,
        },
    )


@csrf_exempt
@require_http_methods(["POST"])
def execute_cpp(request):
    """Compile and execute C++ code and return output"""
    import logging
    logger = logging.getLogger(__name__)
    try:
        data = json.loads(request.body)
        code = data.get('code', '')
        stdin_data = data.get('stdin', None)

        logger.info(f'🧾 Received C++ code length: {len(code)}')

        if not code:
            return JsonResponse({'error': 'No code provided'}, status=400)

        executor = CPPExecutor(timeout=10)
        result = executor.execute(code, stdin_data=stdin_data)

        return JsonResponse({
            'success': result.get('success', False),
            'stdout': result.get('stdout', ''),
            'stderr': result.get('stderr', ''),
            'execution_time': result.get('execution_time', 0.0)
        })

    except Exception as e:
        logger.error(f'❌ Error executing C++ code: {str(e)}')
        return JsonResponse({'error': str(e)}, status=500)


def index(request):
    """Home page with language selection"""
    return render(request, 'debugger/home.html')


def _read_debugger_js(filename: str) -> str:
    """Read a debugger JS asset from static/debugger_js so updates apply immediately without collectstatic."""
    from django.conf import settings
    import os
    path = os.path.join(settings.BASE_DIR, 'static', 'debugger_js', filename)
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read().replace('</script>', '<\\/script>')
    except OSError:
        return ''


def rust_editor(request):
    """Rust debugger interface"""
    return render(request, 'debugger/rust_editor.html', {
        'inline_examples_js': _read_debugger_js('rust-examples.js'),
        'inline_editor_js': _read_debugger_js('editor.js'),
        'inline_memory_js': _read_debugger_js('memory-visualizer.js'),
        'inline_main_js': _read_debugger_js('main.js'),
        'feedback_count': ToolFeedback.objects.count(),
    })


def python_editor(request):
    """Python programming interface"""
    return render(request, 'debugger/python_editor.html')


@csrf_exempt
@require_http_methods(["POST"])
def execute_code(request):
    """Execute Rust code with Miri and return memory trace"""
    import logging
    logger = logging.getLogger(__name__)
    
    # Log the incoming HTTP request
    logger.info('=' * 80)
    logger.info('📥 [HTTP REQUEST RECEIVED - RUST]')
    logger.info(f'   Method: {request.method}')
    logger.info(f'   Path: {request.path}')
    logger.info(f'   Content-Type: {request.content_type}')
    logger.info(f'   Remote Address: {request.META.get("REMOTE_ADDR")}')
    logger.info('=' * 80)
    
    try:
        data = json.loads(request.body)
        code = data.get('code', '')
        use_miri = data.get('use_miri', True)  # Default to Miri execution
        
        logger.info(f'🦀 Rust code length: {len(code)} characters')
        logger.info(f'🔧 Use Miri: {use_miri}')
        
        if not code:
            return JsonResponse({'error': 'No code provided'}, status=400)
        
        # Create execution record
        execution = CodeExecution.objects.create(code=code, status='running')
        
        # Execute Rust code normally and attach real Stack/Heap/Ownership memory snapshot
        executor = RustExecutor()
        result = executor.execute_normal(code)

        memory_trace = None
        if result.get('success'):
            try:
                trace_result = RustStepTracer().trace(code)
                if trace_result.get('success') and trace_result.get('steps'):
                    memory_trace = RustStepTracer.get_summary_memory(trace_result['steps'])
            except Exception:
                memory_trace = None

        execution.execution_output = result.get('stdout', '')
        execution.miri_trace = memory_trace
        execution.status = 'completed' if result.get('success') else 'failed'
        execution.save()

        return JsonResponse({
            'execution_id': execution.id,
            'success': result.get('success', False),
            'stdout': result.get('stdout', ''),
            'stderr': result.get('stderr', ''),
            'memory_trace': memory_trace,
            'mode': 'normal'
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def step_execute_code(request):
    """Execute Rust code line-by-line and return per-step state snapshots."""
    try:
        data = json.loads(request.body)
        code = data.get('code', '')
        if not code or not code.strip():
            return JsonResponse({'error': 'No code provided'}, status=400)

        tracer = RustStepTracer()
        result = tracer.trace(code)
        return JsonResponse({
            'success': result.get('success', False),
            'steps': result.get('steps', []),
            'total_steps': len(result.get('steps', [])),
            'stdout': result.get('stdout', ''),
            'stderr': result.get('stderr', ''),
            'engine': result.get('engine', 'gdb'),
            'truncated': result.get('truncated', False),
            'mode': 'step',
        })
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def _over_rate_limit(key: str, limit: int, ttl: int = 3600) -> bool:
    count = cache.get(key, 0)
    if count >= limit:
        return True
    cache.set(key, count + 1, ttl)
    return False


@csrf_exempt
@require_http_methods(["POST"])
def submit_tool_feedback(request):
    """Save Rust Visual Memory Debugger feedback (requiring DPDP Act 2023 consent) and email Apt Computing Labs."""
    logger = logging.getLogger(__name__)
    try:
        data = json.loads(request.body)
    except (ValueError, TypeError):
        return JsonResponse({'error': 'Invalid JSON payload.'}, status=400)

    name = (data.get('name') or '').strip()[:100]
    email = (data.get('email') or '').strip().lower()
    category = (data.get('category') or 'General Feedback').strip()[:80]
    message = (data.get('message') or '').strip()[:3000]
    dpdp_consent = bool(data.get('dpdp_consent'))
    try:
        rating = int(data.get('rating', 5))
    except (ValueError, TypeError):
        rating = 5
    rating = max(1, min(5, rating))

    if not name or not message:
        return JsonResponse({'error': 'Please provide your name and feedback message.'}, status=400)
    try:
        validate_email(email)
    except ValidationError:
        return JsonResponse({'error': 'Please enter a valid email address.'}, status=400)
    if not dpdp_consent:
        return JsonResponse(
            {'error': 'Consent under the DPDP Act, 2023 is required to submit feedback.'},
            status=400,
        )

    ip = request.META.get('REMOTE_ADDR', 'unknown')
    if _over_rate_limit(f'rust_fb_ip_{ip}', 10) or _over_rate_limit(f'rust_fb_email_{email}', 5):
        return JsonResponse({'error': 'Too many feedback submissions. Please try again later.'}, status=429)

    consent_time = timezone.now()
    feedback = ToolFeedback.objects.create(
        name=name,
        email=email,
        category=category,
        rating=rating,
        message=message,
        dpdp_consent=True,
        dpdp_consent_timestamp=consent_time,
    )

    from_email = getattr(settings, 'DEFAULT_FROM_EMAIL', 'kamal@aptcomputinglabs.com')
    admin_email = getattr(settings, 'CONTACT_ADMIN_EMAIL', 'kamal@aptcomputinglabs.com')
    email_sent = True

    try:
        send_mail(
            f'ACL Rust Debugger Feedback [{category}] ({rating}/5) — {name}',
            f'Tool: Rust Visual Memory Debugger (/coding-practices/rust/)\n'
            f'Name: {name}\n'
            f'Email: {email}\n'
            f'Category: {category}\n'
            f'Rating: {rating}/5\n'
            f'DPDP Act 2023 Consent: Granted ({consent_time.isoformat()})\n\n'
            f'Feedback:\n{message}\n',
            from_email,
            [admin_email],
            fail_silently=False,
        )
        try:
            send_mail(
                'Thank you for your feedback — Apt Computing Labs',
                f'Hi {name},\n\n'
                f'Thank you for sharing your feedback on the Rust Visual Memory Debugger!\n'
                f'We have recorded your message under "{category}" (Rating: {rating}/5) and will review it soon.\n\n'
                f'— Apt Computing Labs',
                from_email,
                [email],
                fail_silently=True,
            )
        except Exception:
            logger.exception('Failed to send confirmation email to feedback sender')
    except Exception:
        email_sent = False
        logger.exception('Feedback saved to DB (ID %s) but email delivery failed', feedback.id)

    total_count = ToolFeedback.objects.count()
    return JsonResponse({
        'success': True,
        'email_sent': email_sent,
        'total_count': total_count,
        'feedback': {
            'id': feedback.id,
            'name': feedback.name,
            'category': feedback.category,
            'rating': feedback.rating,
            'message': feedback.message,
            'created_at': timezone.localtime(feedback.created_at).strftime('%d %b %Y, %I:%M %p'),
        },
        'message': (
            'Thank you! Your feedback has been saved and emailed to Apt Computing Labs.'
            if email_sent
            else 'Thank you! Your feedback has been saved (email notification will be retried).'
        ),
    })


@require_http_methods(["GET"])
def list_tool_feedbacks(request):
    """Return saved feedback records for the Rust Visual Memory Debugger (privacy-safe: omits emails)."""
    items = list(ToolFeedback.objects.all()[:100])
    total = ToolFeedback.objects.count()
    avg_rating = round(sum(f.rating for f in items) / len(items), 1) if items else 0.0

    return JsonResponse({
        'success': True,
        'total': total,
        'avg_rating': avg_rating,
        'feedbacks': [
            {
                'id': f.id,
                'name': f.name,
                'category': f.category,
                'rating': f.rating,
                'message': f.message,
                'created_at': timezone.localtime(f.created_at).strftime('%d %b %Y, %I:%M %p'),
            }
            for f in items
        ],
    })


@require_http_methods(["GET"])
def get_execution(request, execution_id):
    """Get execution details"""
    try:
        execution = CodeExecution.objects.get(id=execution_id)
        return JsonResponse({
            'id': execution.id,
            'code': execution.code,
            'output': execution.execution_output,
            'memory_trace': execution.miri_trace,
            'status': execution.status,
            'created_at': execution.created_at.isoformat(),
        })
    except CodeExecution.DoesNotExist:
        return JsonResponse({'error': 'Execution not found'}, status=404)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def execute_python_code(request):
    """Execute Python code and return output"""
    import logging
    logger = logging.getLogger(__name__)
    
    # Log the incoming HTTP request
    logger.info('=' * 80)
    logger.info('📥 [HTTP REQUEST RECEIVED]')
    logger.info(f'   Method: {request.method}')
    logger.info(f'   Path: {request.path}')
    logger.info(f'   Content-Type: {request.content_type}')
    logger.info(f'   Remote Address: {request.META.get("REMOTE_ADDR")}')
    logger.info(f'   Timestamp: {request.META.get("HTTP_DATE", "N/A")}')
    logger.info('=' * 80)
    
    try:
        data = json.loads(request.body)
        code = data.get('code', '')
        
        logger.info(f'📝 Code length: {len(code)} characters')
        logger.info(f'📝 First 100 chars: {code[:100]}...')
        
        if not code:
            logger.warning('⚠️  No code provided in request')
            return JsonResponse({'error': 'No code provided'}, status=400)
        
        logger.info('🚀 Executing Python code...')
        
        # Execute Python code
        executor = PythonExecutor(timeout=30)
        result = executor.execute(code)
        
        logger.info(f'✅ Execution completed - Success: {result.get("success", False)}')
        logger.info(f'⏱️  Execution time: {result.get("execution_time", 0.0):.3f}s')
        
        return JsonResponse({
            'success': result.get('success', False),
            'stdout': result.get('stdout', ''),
            'stderr': result.get('stderr', ''),
            'execution_time': result.get('execution_time', 0.0),
            'plots': result.get('plots', [])
        })
    
    except Exception as e:
        logger.error(f'❌ Error executing Python code: {str(e)}')
        return JsonResponse({'error': str(e)}, status=500)
