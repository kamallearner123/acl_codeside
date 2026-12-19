from django.views.generic import ListView, DetailView
from django.shortcuts import get_object_or_404, redirect, render
from django.http import Http404
from django.utils.http import url_has_allowed_host_and_scheme
from django.core.cache import cache
from django.core.exceptions import ValidationError
from django.core.mail import send_mail
from django.core.validators import validate_email
from django.contrib import messages
import hmac
import os
import secrets
import time
import logging
from django.conf import settings
from django.views.static import serve
from django.contrib.auth.decorators import login_required
from .models import Course, GroupFeedback

logger = logging.getLogger(__name__)

CRASH_COURSE_SLUGS = (
    'agentic-ai-using-python-crash-course',
    'stm32-programming-crash-course',
    'rust-programming-crash-course',
)

CRASH_COURSE_META = {
    'agentic-ai-using-python-crash-course': {
        'duration_label': '4 Days (12 Hours)',
        'badge_label': '4 DAYS • 12 HRS',
        'student_fee': '₹1,500/-',
        'countdown_target': '2026-12-28T08:00:00+05:30',
        'countdown_label': '28–31 Dec 2026 (Mon–Thu) • 8:00 AM – 11:00 AM IST',
        'slot_order': 1,
        'slot_tag': 'MORNING TRACK',
        'time_short': '8:00 AM – 11:00 AM IST',
        'icon': 'fa-robot',
        'accent_bar': 'from-indigo-500 via-purple-500 to-brand-coral',
        'accent_bg': 'bg-indigo-50 text-indigo-600',
        'accent_pill': 'bg-indigo-100 text-indigo-700',
        'highlights': ('LLM APIs & Pydantic', 'ReAct Tools', 'Agentic RAG & MCP', 'Multi-Agent Capstone'),
    },
    'stm32-programming-crash-course': {
        'duration_label': '4 Days (12 Hours)',
        'badge_label': '4 DAYS • 12 HRS',
        'student_fee': '₹1,500/-',
        'countdown_target': '2026-12-28T12:00:00+05:30',
        'countdown_label': '28–31 Dec 2026 (Mon–Thu) • 12:00 PM – 3:00 PM IST',
        'slot_order': 2,
        'slot_tag': 'AFTERNOON TRACK',
        'time_short': '12:00 PM – 3:00 PM IST',
        'icon': 'fa-microchip',
        'accent_bar': 'from-sky-500 via-blue-600 to-cyan-500',
        'accent_bg': 'bg-sky-50 text-sky-600',
        'accent_pill': 'bg-sky-100 text-sky-700',
        'highlights': ('CubeIDE & GPIO', 'EXTI / Timers / PWM', 'UART DMA / I²C / SPI', 'ST-LINK Debugging'),
    },
    'rust-programming-crash-course': {
        'duration_label': '4 Days (12 Hours)',
        'badge_label': '4 DAYS • 12 HRS',
        'student_fee': '₹1,500/-',
        'countdown_target': '2026-12-28T15:30:00+05:30',
        'countdown_label': '28–31 Dec 2026 (Mon–Thu) • 3:30 PM – 6:30 PM IST',
        'slot_order': 3,
        'slot_tag': 'EVENING TRACK',
        'time_short': '3:30 PM – 6:30 PM IST',
        'icon': 'fa-shield-alt',
        'accent_bar': 'from-orange-500 via-brand-coral to-rose-500',
        'accent_bg': 'bg-orange-50 text-orange-600',
        'accent_pill': 'bg-orange-100 text-orange-700',
        'highlights': ('Ownership & Borrowing', 'Lifetimes & Slices', 'Enums, Traits & Result', 'Fearless Concurrency'),
    },
}

COURSE_GROUPS = (
    {
        'title': 'Year-End Crash Courses (28–31 Dec 2026)',
        'icon': 'fa-bolt',
        'is_crash_group': True,
        'subtitle': 'Monday–Thursday • Live Zoom Meetings • Recorded Videos • LMS Access • Trainer: Kamal Kumar Mukiri',
        'slugs': set(CRASH_COURSE_SLUGS),
    },
    {
        'title': 'STM32+C+Rust+Autmotive',
        'icon': 'fa-microchip',
        'url_name': 'courses:stm32_automotive_group',
        'slugs': {
            'arm-cortex-m-architecture',
            'stm32-firmware-development-with-c',
            'embedded-rust-with-stm32',
            'visualise-stm32',
            'designing-embedded-systems-projects-stm32-ti-esp32',
        },
    },
    {
        'title': 'Embedded Systems and IoT',
        'icon': 'fa-microchip',
        'slugs': {
            'c-system-programming',
            'exploring-zephyr-using-stm32',
            'iot-devices',
            'linux-os-concepts',
            'rust-programming',
            'realization-of-rust-from-c',
            'designing-embedded-systems-projects-stm32-ti-esp32',
            'professional-c-in-embedded-systems',
        },
    },
    {
        'title': 'AI/ML and Agentic AI',
        'icon': 'fa-brain',
        'slugs': {
            'agentic-ai',
            'agentic-ai-learn-by-examples',
            'agentic-ai-python-automation',
            'ml-python',
            'python-programming',
        },
    },
    {
        'title': 'Cyber security',
        'icon': 'fa-shield-alt',
        'slugs': {'networking-security'},
    },
)

# Course books require a Google sign-in before they can be opened.
course_login_required = login_required(login_url='courses:google_signin')

ZEPHYR_BOOK_DIR = os.path.join(settings.BASE_DIR, 'private_books', 'zephyr_stm32')

STM32_C_BOOK_DIR = os.path.join(settings.BASE_DIR, 'private_books', 'stm32_c_firmware')

C_PROFESSIONAL_BOOK_DIR = os.path.join(settings.BASE_DIR, 'private_books', 'c_programming_professional')

@course_login_required
def c_professional_book_index(request):
    """Serve the root index of the C Programming for Professional Engineers digital book."""
    return serve(request, 'index.html', document_root=C_PROFESSIONAL_BOOK_DIR)

@course_login_required
def c_professional_book_serve(request, subpath):
    """Serve chapters, stylesheets, scripts and assets for the Professional C book."""
    if not subpath:
        subpath = 'index.html'
    elif subpath.endswith('/'):
        subpath = os.path.join(subpath, 'index.html')
    return serve(request, subpath, document_root=C_PROFESSIONAL_BOOK_DIR)

@course_login_required
def stm32_c_book_index(request):
    """Serve the root index of the Programming STM32 with C digital book."""
    return serve(request, 'index.html', document_root=STM32_C_BOOK_DIR)

@course_login_required
def stm32_c_book_serve(request, subpath):
    """Serve chapters, stylesheets, scripts and assets for the Programming STM32 with C book."""
    if not subpath:
        subpath = 'index.html'
    elif subpath.endswith('/'):
        subpath = os.path.join(subpath, 'index.html')
    return serve(request, subpath, document_root=STM32_C_BOOK_DIR)

STM32_RUST_BOOK_DIR = os.path.join(settings.BASE_DIR, 'private_books', 'stm32_rust_firmware')

@course_login_required
def stm32_rust_book_index(request):
    """Serve the root index of the Embedded Rust with STM32 digital book."""
    return serve(request, 'index.html', document_root=STM32_RUST_BOOK_DIR)

@course_login_required
def stm32_rust_book_serve(request, subpath):
    """Serve chapters, stylesheets, scripts and assets for the Embedded Rust with STM32 book."""
    if not subpath:
        subpath = 'index.html'
    elif subpath.endswith('/'):
        subpath = os.path.join(subpath, 'index.html')
    return serve(request, subpath, document_root=STM32_RUST_BOOK_DIR)

RUST_FROM_C_BOOK_DIR = os.path.join(settings.BASE_DIR, 'private_books', 'realization_rust_from_c')

@course_login_required
def rust_from_c_book_index(request):
    """Serve the Rust course materials for C/C++ developers."""
    return serve(request, 'index.html', document_root=RUST_FROM_C_BOOK_DIR)

@course_login_required
def rust_from_c_book_serve(request, subpath):
    """Serve pages and assets for the Rust course materials."""
    if not subpath:
        subpath = 'index.html'
    elif subpath.endswith('/'):
        subpath = os.path.join(subpath, 'index.html')
    return serve(request, subpath, document_root=RUST_FROM_C_BOOK_DIR)

ELECTRONICS_SENSORS_BOOK_DIR = os.path.join(
    settings.BASE_DIR, 'private_books', 'basic_electronics_sensors_actuators'
)

@course_login_required
def electronics_sensors_book_index(request):
    """Serve the standalone electronics, sensors and actuators handbook."""
    return serve(request, 'index.html', document_root=ELECTRONICS_SENSORS_BOOK_DIR)

CORTEXM_BOOK_DIR = os.path.join(settings.BASE_DIR, 'private_books', 'cortexm_architecture')

@course_login_required
def cortexm_book_index(request):
    """Serve the root index of the ARM Cortex-M Architecture digital book."""
    return serve(request, 'index.html', document_root=CORTEXM_BOOK_DIR)

@course_login_required
def cortexm_book_serve(request, subpath):
    """Serve chapters, stylesheets, scripts and assets for the ARM Cortex-M Architecture book."""
    if not subpath:
        subpath = 'index.html'
    elif subpath.endswith('/'):
        subpath = os.path.join(subpath, 'index.html')
    return serve(request, subpath, document_root=CORTEXM_BOOK_DIR)

EMBEDDED_PROJECTS_BOOK_DIR = os.path.join(
    settings.BASE_DIR, 'private_books', 'designing_embedded_systems_projects'
)

@course_login_required
def embedded_projects_book_index(request):
    """Serve the root index of the Designing Embedded Systems Projects digital book."""
    return serve(request, 'index.html', document_root=EMBEDDED_PROJECTS_BOOK_DIR)

@course_login_required
def embedded_projects_book_serve(request, subpath):
    """Serve chapters, stylesheets, scripts and assets for the Designing Embedded Systems Projects book."""
    if not subpath:
        subpath = 'index.html'
    elif subpath.endswith('/'):
        subpath = os.path.join(subpath, 'index.html')
    return serve(request, subpath, document_root=EMBEDDED_PROJECTS_BOOK_DIR)

VISUALISE_STM32_DIR = os.path.join(settings.BASE_DIR, 'private_books', 'visualise_stm32')

@course_login_required
def visualise_stm32_book_index(request):
    """Serve the interactive STM32 data-flow visualiser."""
    return serve(request, 'index.html', document_root=VISUALISE_STM32_DIR)

@course_login_required
def visualise_stm32_book_serve(request, subpath):
    """Serve assets for the interactive STM32 data-flow visualiser."""
    if not subpath:
        subpath = 'index.html'
    elif subpath.endswith('/'):
        subpath = os.path.join(subpath, 'index.html')
    return serve(request, subpath, document_root=VISUALISE_STM32_DIR)

@course_login_required
def zephyr_book_index(request):
    """Serve the root index of the Exploring Zephyr using STM32 digital book."""
    return serve(request, 'index.html', document_root=ZEPHYR_BOOK_DIR)

@course_login_required
def zephyr_book_serve(request, subpath):
    """Serve chapters, stylesheets, scripts, images and assets for the Zephyr digital book."""
    if not subpath:
        subpath = 'index.html'
    elif subpath.endswith('/'):
        subpath = os.path.join(subpath, 'index.html')
    return serve(request, subpath, document_root=ZEPHYR_BOOK_DIR)

def google_signin(request):
    """Landing page with the 'Continue with Google' button shown before a course opens."""
    next_url = request.GET.get('next', '')
    if not url_has_allowed_host_and_scheme(next_url, allowed_hosts={request.get_host()}, require_https=request.is_secure()):
        next_url = ''
    if request.user.is_authenticated:
        return redirect(next_url or 'courses:list')
    return render(request, 'courses/google_signin.html', {'next': next_url})


class CourseListView(ListView):
    model = Course
    template_name = 'courses/list.html'
    context_object_name = 'courses'

    def get_queryset(self):
        """Return courses deduplicated by title (case-insensitive), keeping the first occurrence."""
        qs = list(super().get_queryset().order_by('title'))
        seen = set()
        unique = []
        for c in qs:
            key = (c.title or '').strip().lower()
            if key and key not in seen:
                seen.add(key)
                unique.append(c)
        return unique

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        grouped_courses = [
            {
                'title': group['title'],
                'icon': group['icon'],
                'url_name': group.get('url_name'),
                'is_crash_group': group.get('is_crash_group', False),
                'subtitle': group.get('subtitle', ''),
                'courses': [],
            }
            for group in COURSE_GROUPS
        ]
        groups_by_slug = {
            slug: group
            for definition, group in zip(COURSE_GROUPS, grouped_courses)
            for slug in definition['slugs']
        }
        other_courses = {
            'title': 'Other Courses',
            'icon': 'fa-book-open',
            'is_crash_group': False,
            'subtitle': '',
            'courses': [],
        }

        for course in context['courses']:
            course.crash_meta = CRASH_COURSE_META.get(course.slug)
            group = groups_by_slug.get(course.slug, other_courses)
            group['courses'].append(course)

        for group in grouped_courses:
            if group['is_crash_group']:
                group['courses'].sort(
                    key=lambda c: (CRASH_COURSE_META.get(c.slug) or {}).get('slot_order', 99)
                )

        context['course_groups'] = [
            group for group in grouped_courses if group['courses']
        ]
        if other_courses['courses']:
            context['course_groups'].append(other_courses)
        return context

class CourseDetailView(DetailView):
    model = Course
    template_name = 'courses/detail.html'
    context_object_name = 'course'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context['crash_meta'] = CRASH_COURSE_META.get(self.object.slug)
        return context


STM32_AUTOMOTIVE_COURSE_SLUGS = (
    'arm-cortex-m-architecture',
    'stm32-firmware-development-with-c',
    'embedded-rust-with-stm32',
    'visualise-stm32',
    'designing-embedded-systems-projects-stm32-ti-esp32',
)

FEEDBACK_SESSION_KEY = 'pending_stm32_group_feedback'
FEEDBACK_CODE_TTL = 10 * 60
FEEDBACK_MAX_ATTEMPTS = 5
FEEDBACK_MAX_SENDS_PER_EMAIL_HOUR = 3
FEEDBACK_MAX_SENDS_PER_IP_HOUR = 10

STM32_GROUP_COURSES = (
    ('arm-cortex-m-architecture', 'ARM Cortex-M Architecture for Embedded Engineers'),
    ('stm32-firmware-development-with-c', 'Programming STM32 with C'),
    ('embedded-rust-with-stm32', 'Embedded Rust with STM32'),
    ('visualise-stm32', 'Visualise STM32'),
    ('designing-embedded-systems-projects-stm32-ti-esp32', 'Designing & Developing Embedded Systems Projects'),
)


def stm32_automotive_group(request):
    courses_by_slug = {
        course.slug: course
        for course in Course.objects.filter(slug__in=STM32_AUTOMOTIVE_COURSE_SLUGS)
    }
    courses = [
        courses_by_slug[slug]
        for slug, _title in STM32_GROUP_COURSES
        if slug in courses_by_slug
    ]
    display_titles = dict(STM32_GROUP_COURSES)
    for course in courses:
        course.group_display_title = display_titles[course.slug]
    return render(request, 'courses/stm32_automotive_group.html', {
        'group_title': 'STM32+C+Rust+Autmotive',
        'group_courses': courses,
        'feedback_topics': GroupFeedback.Topic.choices,
        'feedback_courses': tuple((title, title) for _slug, title in STM32_GROUP_COURSES),
        'feedback_form_action': 'courses:stm32_group_feedback',
    })


def stm32_group_feedback(request):
    if request.method != 'POST':
        return redirect('courses:stm32_automotive_group')

    name = request.POST.get('name', '').strip()
    email = request.POST.get('email', '').strip().lower()
    course = request.POST.get('course', '').strip()
    topic = request.POST.get('topic', '').strip()
    message = request.POST.get('message', '').strip()

    try:
        validate_email(email)
    except ValidationError:
        messages.error(request, 'Please enter a valid email address.')
        return redirect('courses:stm32_automotive_group')

    valid_courses = {title for _slug, title in STM32_GROUP_COURSES}
    valid_topics = {value for value, _label in GroupFeedback.Topic.choices}
    if not name or len(name) > 100 or not message or len(message) > 3000:
        messages.error(request, 'Please provide your name and a message of no more than 3,000 characters.')
        return redirect('courses:stm32_automotive_group')
    if course and course not in valid_courses:
        messages.error(request, 'Please select a course from this group.')
        return redirect('courses:stm32_automotive_group')
    if topic not in valid_topics:
        messages.error(request, 'Please choose a feedback topic.')
        return redirect('courses:stm32_automotive_group')

    ip = request.META.get('REMOTE_ADDR', 'unknown')
    if (
        _over_limit(f'stm32_feedback_ip_{ip}', FEEDBACK_MAX_SENDS_PER_IP_HOUR)
        or _over_limit(f'stm32_feedback_email_{email}', FEEDBACK_MAX_SENDS_PER_EMAIL_HOUR)
    ):
        messages.error(request, 'Too many verification requests. Please try again later.')
        return redirect('courses:stm32_automotive_group')

    pending = {
        'name': name,
        'email': email,
        'course': course,
        'topic': topic,
        'message': message,
        'code': f'{secrets.randbelow(10**6):06d}',
        'expires': time.time() + FEEDBACK_CODE_TTL,
        'attempts': 0,
    }
    try:
        send_mail(
            'Verify your Apt Computing Labs group feedback',
            f'Hi {name},\n\nYour verification code is {pending["code"]}. '
            'It expires in 10 minutes. Your feedback is saved only after you verify this code.\n\n'
            'If you did not request this, you can ignore this email.\n\n— Apt Computing Labs',
            settings.DEFAULT_FROM_EMAIL,
            [email],
            fail_silently=False,
        )
    except Exception:
        logger.exception('Error sending STM32 group feedback verification email')
        messages.error(request, 'We could not send a verification email. Please check the address and try again.')
        return redirect('courses:stm32_automotive_group')

    request.session[FEEDBACK_SESSION_KEY] = pending
    messages.success(request, f'We sent a verification code to {email}. Your feedback is saved after verification.')
    return redirect('courses:stm32_group_feedback_verify')


def stm32_group_feedback_verify(request):
    pending = request.session.get(FEEDBACK_SESSION_KEY)
    if not pending:
        messages.error(request, 'There is no feedback awaiting verification. Please submit the form again.')
        return redirect('courses:stm32_automotive_group')

    if request.method == 'POST':
        if time.time() > pending['expires']:
            del request.session[FEEDBACK_SESSION_KEY]
            messages.error(request, 'The verification code expired. Please submit the feedback again.')
            return redirect('courses:stm32_automotive_group')

        pending['attempts'] += 1
        if pending['attempts'] > FEEDBACK_MAX_ATTEMPTS:
            del request.session[FEEDBACK_SESSION_KEY]
            messages.error(request, 'Too many incorrect attempts. Please submit the feedback again.')
            return redirect('courses:stm32_automotive_group')

        code = request.POST.get('code', '').strip()
        if not hmac.compare_digest(code, pending['code']):
            request.session[FEEDBACK_SESSION_KEY] = pending
            messages.error(request, 'That code did not match. Please try again.')
            return redirect('courses:stm32_group_feedback_verify')

        del request.session[FEEDBACK_SESSION_KEY]
        feedback = GroupFeedback.objects.create(
            name=pending['name'],
            email=pending['email'],
            course=pending['course'],
            topic=pending['topic'],
            message=pending['message'],
        )
        email_delivery_failed = False
        try:
            send_mail(
                'Verified feedback for STM32+C+Rust+Autmotive',
                f'Topic: {feedback.get_topic_display()}\n'
                f'Course: {feedback.course or "Whole group"}\n'
                f'Name: {feedback.name}\n'
                f'Email: {feedback.email} (verified)\n\n'
                f'{feedback.message}',
                settings.DEFAULT_FROM_EMAIL,
                ['kamal@aptcomputinglabs.com'],
                fail_silently=False,
            )
        except Exception:
            email_delivery_failed = True
            logger.exception('Verified STM32 group feedback was saved but ACL notification failed')

        try:
            send_mail(
                'We received your Apt Computing Labs feedback',
                f'Hi {feedback.name},\n\nYour email is verified and we have saved your feedback '
                f'about the STM32+C+Rust+Autmotive group.\n\n— Apt Computing Labs',
                settings.DEFAULT_FROM_EMAIL,
                [feedback.email],
                fail_silently=False,
            )
        except Exception:
            email_delivery_failed = True
            logger.exception('Verified STM32 group feedback was saved but confirmation email failed')

        if email_delivery_failed:
            messages.warning(request, 'Your verified feedback was saved, but an email notification could not be delivered.')
        else:
            messages.success(request, 'Email verified. Your feedback has been sent to Apt Computing Labs.')
        return redirect('courses:stm32_automotive_group')

    return render(request, 'courses/group_feedback_verify.html', {
        'email': pending['email'],
        'group_title': 'STM32+C+Rust+Autmotive',
    })

def removed_course(request):
    raise Http404

SESSION_KEY = 'pending_enrollment'
CODE_TTL = 10 * 60
MAX_ATTEMPTS = 5
MAX_SENDS_PER_EMAIL_HOUR = 3
MAX_SENDS_PER_IP_HOUR = 10


def _over_limit(key, limit):
    count = cache.get(key, 0)
    if count >= limit:
        return True
    cache.set(key, count + 1, 3600)
    return False


def _deliver_enrollment(pending, course):
    name, email = pending['name'], pending['email']
    send_mail(
        f"ACL: {course.title}: Participant registration",
        f"Course: {course.title}\n"
        f"Name: {name}\n"
        f"Email: {email} (verified)\n"
        f"Phone: {pending['phone']}\n"
        f"Experience: {pending['experience']}\n"
        f"DPDP Act 2023 Consent: Granted\n",
        settings.DEFAULT_FROM_EMAIL,
        ['kamal@aptcomputinglabs.com'],
        fail_silently=False,
    )
    send_mail(
        f"Registration Confirmation: {course.title}",
        f"Hi {name},\n\n"
        f"Thank you for registering for the course '{course.title}'.\n"
        "We have received your details and our team will get in touch with you shortly.\n\n"
        "Registration Details:\n"
        f"Phone: {pending['phone']}\n"
        f"Experience: {pending['experience']}\n\n"
        "— Apt Computing Labs",
        settings.DEFAULT_FROM_EMAIL,
        [email],
        fail_silently=False,
    )


def enroll_course(request, slug):
    course = get_object_or_404(Course, slug=slug)
    if request.method != 'POST':
        return redirect('courses:detail', slug=slug)

    name = request.POST.get('name', '').strip()[:100]
    email = request.POST.get('email', '').strip().lower()
    phone = request.POST.get('phone', '').strip()[:50]
    experience = request.POST.get('experience', '').strip()[:1000]
    dpdp_consent = request.POST.get('dpdp_consent')

    try:
        validate_email(email)
    except ValidationError:
        messages.error(request, 'Please enter a valid email address.')
        return redirect('courses:detail', slug=slug)
    if not (name and phone and experience):
        messages.error(request, 'Please fill in all required fields.')
        return redirect('courses:detail', slug=slug)
    if not dpdp_consent:
        messages.error(request, 'Consent under the DPDP Act, 2023 is required to enroll.')
        return redirect('courses:detail', slug=slug)

    ip = request.META.get('REMOTE_ADDR', 'unknown')
    if _over_limit(f'enroll_ip_{ip}', MAX_SENDS_PER_IP_HOUR) or _over_limit(f'enroll_email_{email}', MAX_SENDS_PER_EMAIL_HOUR):
        messages.error(request, 'Too many requests. Please try again later.')
        return redirect('courses:detail', slug=slug)

    pending = {
        'slug': slug, 'name': name, 'email': email, 'phone': phone,
        'experience': experience,
        'dpdp_consent': True,
        'code': f'{secrets.randbelow(10**6):06d}',
        'expires': time.time() + CODE_TTL, 'attempts': 0,
    }
    try:
        send_mail(
            'Your Apt Computing Labs verification code',
            f"Hi {name},\n\nYour verification code to enroll in '{course.title}' is: {pending['code']}\n"
            "It expires in 10 minutes. If you did not request this, ignore this email.\n\n"
            "— Apt Computing Labs",
            settings.DEFAULT_FROM_EMAIL,
            [email],
            fail_silently=False,
        )
    except Exception:
        logger.exception('Error sending enrollment verification email')
        messages.error(request, 'We could not send a verification email. Please check the address and try again.')
        return redirect('courses:detail', slug=slug)

    request.session[SESSION_KEY] = pending
    messages.success(request, f'We sent a 6-digit verification code to {email}.')
    return redirect('courses:enroll_verify', slug=slug)


def enroll_verify(request, slug):
    course = get_object_or_404(Course, slug=slug)
    pending = request.session.get(SESSION_KEY)
    if not pending or pending.get('slug') != slug:
        messages.error(request, 'No pending enrollment. Please fill in the enrollment form.')
        return redirect('courses:detail', slug=slug)

    if request.method == 'POST':
        if time.time() > pending['expires']:
            del request.session[SESSION_KEY]
            messages.error(request, 'The code has expired. Please enroll again.')
            return redirect('courses:detail', slug=slug)

        pending['attempts'] += 1
        if pending['attempts'] > MAX_ATTEMPTS:
            del request.session[SESSION_KEY]
            messages.error(request, 'Too many incorrect attempts. Please enroll again.')
            return redirect('courses:detail', slug=slug)

        if not hmac.compare_digest(request.POST.get('code', '').strip(), pending['code']):
            request.session[SESSION_KEY] = pending
            messages.error(request, 'Incorrect code. Please try again.')
            return redirect('courses:enroll_verify', slug=slug)

        del request.session[SESSION_KEY]
        try:
            _deliver_enrollment(pending, course)
            messages.success(request, 'Email verified and your registration has been submitted! A confirmation email has been sent to you.')
        except Exception:
            logger.exception('Error sending enrollment emails')
            messages.warning(request, 'Your registration was received but we could not send the confirmation email.')
        return redirect('courses:detail', slug=slug)

    return render(request, 'courses/enroll_verify.html', {'email': pending['email'], 'course': course})
