from django.test import TestCase
import re

from django.contrib.auth.models import User
from django.core import mail
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import Course, GroupFeedback


class CoursePageTests(TestCase):
    def setUp(self):
        self.embedded_course = Course.objects.create(
            title='IoT Devices',
            slug='iot-devices',
        )
        self.ai_course = Course.objects.create(
            title='Agentic AI',
            slug='agentic-ai',
        )
        self.security_course = Course.objects.create(
            title='Networking and Security',
            slug='networking-security',
        )
        self.rust_from_c_course = Course.objects.create(
            title='Realization of Rust from C',
            slug='realization-of-rust-from-c',
        )
        self.professional_c_course = Course.objects.create(
            title='Professional C in Embedded Systems',
            slug='professional-c-in-embedded-systems',
        )
        self.other_course = Course.objects.create(
            title='New Training Program',
            slug='new-training-program',
        )
        self.group_courses = [
            Course.objects.get_or_create(
                slug=slug,
                defaults={'title': title},
            )[0]
            for slug, title in (
                ('arm-cortex-m-architecture', 'ARM Cortex-M Architecture for Embedded Engineers'),
                ('stm32-firmware-development-with-c', 'STM32 Firmware Development with C'),
                ('embedded-rust-with-stm32', 'Embedded Rust with STM32'),
                ('visualise-stm32', 'Visualise STM32'),
            )
        ]

    def test_course_list_groups_courses_and_keeps_unmapped_courses_visible(self):
        response = self.client.get(reverse('courses:list'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Embedded Systems and IoT')
        self.assertContains(response, 'AI/ML and Agentic AI')
        self.assertContains(response, 'Cyber security')
        self.assertContains(response, reverse('courses:stm32_automotive_group'))
        groups = {
            group['title']: group['courses']
            for group in response.context['course_groups']
        }
        self.assertIn(self.embedded_course, groups['Embedded Systems and IoT'])
        self.assertIn(self.ai_course, groups['AI/ML and Agentic AI'])
        self.assertIn(self.security_course, groups['Cyber security'])
        self.assertIn(self.rust_from_c_course, groups['Embedded Systems and IoT'])
        self.assertIn(self.professional_c_course, groups['Embedded Systems and IoT'])
        self.assertIn(self.other_course, groups['Other Courses'])
        self.assertEqual(
            set(groups['STM32+C+Rust+Autmotive']),
            set(self.group_courses),
        )
        self.assertEqual(
            sum(len(courses) for courses in groups.values()),
            len(response.context['courses']),
        )

    def test_stm32_group_hub_lists_courses_setup_projects_and_feedback(self):
        response = self.client.get(reverse('courses:stm32_automotive_group'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'STM32+C+Rust+Autmotive')
        self.assertContains(response, 'ARM Cortex-M Architecture for Embedded Engineers')
        self.assertContains(response, 'Programming STM32 with C')
        self.assertContains(response, 'Art of Programming using C')
        self.assertContains(
            response,
            reverse(
                'courses:stm32_c_book_serve',
                args=['chapters/ch00-art-of-programming-using-c.html'],
            ),
        )
        self.assertContains(
            response,
            reverse(
                'courses:stm32_c_book_serve',
                args=['chapters/stm32cubeide-shortcuts.html'],
            ),
        )
        self.assertContains(response, 'Embedded Rust with STM32')
        self.assertContains(response, 'Visualise STM32')
        self.assertContains(response, 'NUCLEO-F446RE')
        self.assertContains(response, 'macOS')
        self.assertContains(response, 'Linux')
        self.assertContains(response, 'Windows')
        self.assertContains(response, 'xcode-select --install')
        self.assertContains(response, 'sudo apt install -y git build-essential')
        self.assertContains(response, 'rustup target list --installed')
        self.assertContains(response, 'probe-rs list')
        self.assertContains(response, 'code --version')
        self.assertContains(response, 'Build Finished')
        self.assertContains(response, 'STM32CubeIDE includes the STM32CubeMX')
        self.assertContains(response, 'STM32CubeMX</a> separately')
        self.assertContains(response, 'stm32cubemx-home-check.png')
        self.assertContains(response, 'stm32cubeide-editor-check.png')
        self.assertContains(response, 'Screenshots: what to check after installing the STM32 tools')
        self.assertContains(response, 'Automotive cybersecurity')
        self.assertContains(response, 'Zephyr + industrial automation')
        self.assertContains(response, 'Email me a verification code')

    def test_linux_c_foundations_chapter_is_served_from_the_book(self):
        self.client.force_login(User.objects.create_user('c_reader', 'c_reader@example.com'))
        response = self.client.get(
            reverse(
                'courses:stm32_c_book_serve',
                args=['chapters/ch00-art-of-programming-using-c.html'],
            )
        )

        self.assertEqual(response.status_code, 200)
        content = b''.join(response.streaming_content).decode()
        self.assertIn('Art of Programming using C', content)
        self.assertIn('gcc -std=c17', content)
        self.assertIn('readelf -h', content)
        self.assertIn('gdb ./average', content)
        self.assertIn('CAN signal', content)

    def test_stm32cubeide_shortcuts_page_is_served_and_links_to_group(self):
        self.client.force_login(User.objects.create_user('reader', 'reader@example.com'))
        response = self.client.get(
            reverse(
                'courses:stm32_c_book_serve',
                args=['chapters/stm32cubeide-shortcuts.html'],
            )
        )

        self.assertEqual(response.status_code, 200)
        content = b''.join(response.streaming_content).decode()
        self.assertIn('Keyboard Shortcuts for Code Traversal', content)
        self.assertIn('Ctrl + Shift + T', content)
        self.assertIn('F5 / F6 / F7', content)
        self.assertIn(reverse('courses:stm32_automotive_group'), content)

    @override_settings(EMAIL_BACKEND='django.core.mail.backends.locmem.EmailBackend')
    def test_group_feedback_is_saved_only_after_email_verification(self):
        response = self.client.post(
            reverse('courses:stm32_group_feedback'),
            {
                'name': 'Test Learner',
                'email': 'learner@example.com',
                'course': 'Programming STM32 with C',
                'topic': GroupFeedback.Topic.SUGGESTION,
                'message': 'Please add a simulated CAN gateway project.',
            },
        )

        self.assertRedirects(response, reverse('courses:stm32_group_feedback_verify'))
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(GroupFeedback.objects.count(), 0)
        code = re.search(r'\b(\d{6})\b', mail.outbox[0].body).group(1)
        response = self.client.post(
            reverse('courses:stm32_group_feedback_verify'),
            {'code': code},
        )

        self.assertRedirects(response, reverse('courses:stm32_automotive_group'))
        feedback = GroupFeedback.objects.get()
        self.assertEqual(feedback.email, 'learner@example.com')
        self.assertEqual(feedback.course, 'Programming STM32 with C')
        self.assertEqual(feedback.message, 'Please add a simulated CAN gateway project.')
        self.assertEqual(len(mail.outbox), 3)
        self.assertEqual(mail.outbox[1].to, ['kamal@aptcomputinglabs.com'])
        self.assertIn('learner@example.com (verified)', mail.outbox[1].body)
        self.assertEqual(mail.outbox[2].to, ['learner@example.com'])

    def test_course_detail_offers_a_printable_manual(self):
        response = self.client.get(
            reverse('courses:detail', args=[self.embedded_course.slug])
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Print Manual / Save as PDF')
        self.assertContains(response, 'window.print()')

    def test_new_courses_link_to_their_complete_readers(self):
        rust_response = self.client.get(
            reverse('courses:detail', args=[self.rust_from_c_course.slug])
        )
        c_response = self.client.get(
            reverse('courses:detail', args=[self.professional_c_course.slug])
        )

        self.assertContains(
            rust_response,
            reverse('courses:rust_from_c_book_index'),
        )
        self.assertContains(
            c_response,
            reverse('courses:c_professional_book_index'),
        )
        self.assertContains(rust_response, 'DURATION TO BE ANNOUNCED')

    def test_visualise_stm32_course_links_to_interactive_book(self):
        course = Course.objects.get(slug='visualise-stm32')
        response = self.client.get(reverse('courses:detail', args=[course.slug]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Open Interactive Visualiser')
        self.assertContains(response, '22 step-by-step flows')
        self.assertContains(response, 'persistent, clickable STM32L476RG Cortex-M4 block')
        self.assertContains(
            response,
            reverse('courses:visualise_stm32_book_index'),
        )

    def test_visualise_stm32_book_and_assets_are_served(self):
        self.client.force_login(User.objects.create_user('reader', 'reader@example.com'))
        book_response = self.client.get(
            reverse('courses:visualise_stm32_book_index')
        )
        css_response = self.client.get(
            reverse(
                'courses:visualise_stm32_book_serve',
                args=['style.css'],
            )
        )
        js_response = self.client.get(
            reverse(
                'courses:visualise_stm32_book_serve',
                args=['app.js'],
            )
        )

        self.assertEqual(book_response.status_code, 200)
        book_content = b''.join(book_response.streaming_content).decode()
        self.assertIn('Visualise STM32', book_content)
        self.assertIn('01 · MASTER ARCHITECTURE', book_content)
        self.assertIn('id="flow-prompt-panel"', book_content)
        self.assertIn('id="flow-prompt-title"', book_content)
        self.assertIn('architecture-diagram', book_content)
        self.assertEqual(css_response.status_code, 200)
        self.assertEqual(js_response.status_code, 200)
        css_content = b''.join(css_response.streaming_content).decode()
        self.assertIn('.bus-wire.is-context { stroke-width: 1.5', css_content)
        self.assertIn('.diagram-edge.is-current { stroke:', css_content)
        self.assertIn('stroke-width: 1.6', css_content)
        js_content = b''.join(js_response.streaming_content).decode()
        self.assertIn('Power-on and reset', js_content)
        self.assertIn('AHB bus matrix', js_content)
        self.assertIn('instruction address + fetch control', js_content)
        self.assertIn('read data', js_content)
        self.assertIn('write data', js_content)
        self.assertIn('must have 22 detailed flows', js_content)
        self.assertIn('22 detailed flows', js_content)
        self.assertIn('Show prompt for flow', js_content)
        self.assertIn('renderFlowPrompt', js_content)
        self.assertIn('Power-on and reset', js_content)


class CourseBookSignInTests(TestCase):
    BOOK_URL_NAMES = [
        ('courses:cortexm_book_index', []),
        ('courses:stm32_c_book_index', []),
        ('courses:stm32_rust_book_index', []),
        ('courses:rust_from_c_book_index', []),
        ('courses:electronics_sensors_book_index', []),
        ('courses:visualise_stm32_book_index', []),
        ('courses:zephyr_book_index', []),
        ('courses:cortexm_book_serve', ['chapters/ch01.html']),
    ]

    def test_signed_out_visitor_is_sent_to_google_signin_and_back(self):
        for name, args in self.BOOK_URL_NAMES:
            url = reverse(name, args=args)
            response = self.client.get(url)
            self.assertRedirects(
                response,
                f"{reverse('courses:google_signin')}?next={url}",
                fetch_redirect_response=False,
            )

    def test_signed_in_user_can_open_book(self):
        self.client.force_login(User.objects.create_user('reader', 'reader@example.com'))
        response = self.client.get(reverse('courses:cortexm_book_index'))
        self.assertEqual(response.status_code, 200)

    def test_new_course_readers_serve_supplied_and_created_materials(self):
        self.client.force_login(User.objects.create_user('reader', 'reader@example.com'))
        rust_response = self.client.get(reverse('courses:rust_from_c_book_index'))
        rust_chapter = self.client.get(
            reverse(
                'courses:rust_from_c_book_serve',
                args=['session_2_ownership.html'],
            )
        )
        electronics_response = self.client.get(
            reverse('courses:electronics_sensors_book_index')
        )

        self.assertEqual(rust_response.status_code, 200)
        self.assertEqual(rust_chapter.status_code, 200)
        self.assertIn(
            'The Rust Cybersecurity Book',
            b''.join(rust_response.streaming_content).decode(),
        )
        self.assertIn(
            'Ownership',
            b''.join(rust_chapter.streaming_content).decode(),
        )
        self.assertEqual(electronics_response.status_code, 200)
        electronics_content = b''.join(electronics_response.streaming_content).decode()
        self.assertIn('Basic Electronics with Sensors and Actuators', electronics_content)
        self.assertIn('Wheatstone bridge', electronics_content)
        self.assertIn('No microcontroller or software is required', electronics_content)

    def test_books_are_not_reachable_through_static_urls(self):
        for folder in ('cortexm_architecture', 'stm32_c_firmware', 'stm32_rust_firmware',
                       'visualise_stm32', 'zephyr_stm32', 'realization_rust_from_c',
                       'basic_electronics_sensors_actuators'):
            self.assertEqual(self.client.get(f'/static/{folder}/index.html').status_code, 404)

    def test_signin_page_offers_google_and_ignores_offsite_next(self):
        response = self.client.get(reverse('courses:google_signin'), {'next': 'https://evil.example/'})
        self.assertContains(response, 'Continue with Google')
        self.assertNotContains(response, 'name="next"')


class CourseEnrollmentDPDPTests(TestCase):
    def setUp(self):
        self.course = Course.objects.create(
            title='Professional C in Embedded Systems',
            slug='professional-c-in-embedded-systems',
        )

    def test_enrollment_modal_contains_dpdp_act_notice_and_checkbox(self):
        response = self.client.get(reverse('courses:detail', args=[self.course.slug]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Consent for Processing Personal Data (DPDP Act, 2023)')
        self.assertContains(response, 'name="dpdp_consent"')
        self.assertContains(response, 'Digital Personal Data Protection (DPDP) Act, 2023')
        self.assertContains(response, 'kamal@aptcomputinglabs.com')

    def test_enrollment_fails_without_dpdp_consent(self):
        response = self.client.post(
            reverse('courses:enroll', args=[self.course.slug]),
            {
                'name': 'Priya Sharma',
                'email': 'priya@example.com',
                'phone': '+91 9876543210',
                'experience': '3 years firmware engineer',
            },
            follow=True,
        )
        self.assertContains(response, 'Consent under the DPDP Act, 2023 is required to enroll.')
        self.assertEqual(len(mail.outbox), 0)

    def test_enrollment_succeeds_with_dpdp_consent(self):
        response = self.client.post(
            reverse('courses:enroll', args=[self.course.slug]),
            {
                'name': 'Priya Sharma',
                'email': 'priya@example.com',
                'phone': '+91 9876543210',
                'experience': '3 years firmware engineer',
                'dpdp_consent': 'yes',
            },
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'We sent a 6-digit verification code to priya@example.com.')
        self.assertEqual(len(mail.outbox), 1)
        self.assertIn('verification code', mail.outbox[0].subject)

        # Verify email OTP
        session = self.client.session
        pending = session.get('pending_enrollment')
        self.assertIsNotNone(pending)
        self.assertTrue(pending.get('dpdp_consent'))
        code = pending['code']

        verify_response = self.client.post(
            reverse('courses:enroll_verify', args=[self.course.slug]),
            {'code': code},
            follow=True,
        )
        self.assertContains(verify_response, 'Email verified and your registration has been submitted')
        self.assertEqual(len(mail.outbox), 3)  # OTP + Admin notification + User confirmation
        admin_email = mail.outbox[1]
        self.assertIn('DPDP Act 2023 Consent: Granted', admin_email.body)


class CrashCoursesTests(TestCase):
    def setUp(self):
        self.rust_crash = Course.objects.create(
            title='Rust Programming (Crash Course)',
            slug='rust-programming-crash-course',
            duration_hours=12,
            fee='₹2,500/- (incl. GST)',
            timing='Mon–Thu • 3:30 PM – 6:30 PM IST',
            start_date='28–31 December 2026 (Monday–Thursday)',
            trainers='Kamal Kumar Mukiri',
            training_mode='Live Online via Zoom + LMS Portal',
            recordings_info='Same-day HD Zoom session recordings hosted on LMS (3 months access).',
            materials_info='Dedicated LMS facility with Cargo project templates.',
            prerequisites='Familiarity with any programming language.',
        )
        self.ai_crash = Course.objects.create(
            title='Agentic AI using Python (Crash Course)',
            slug='agentic-ai-using-python-crash-course',
            duration_hours=12,
            fee='₹2,500/- (incl. GST)',
            timing='Mon–Thu • 8:00 AM – 11:00 AM IST',
            start_date='28–31 December 2026 (Monday–Thursday)',
            trainers='Kamal Kumar Mukiri',
            training_mode='Live Online via Zoom + LMS Portal',
            recordings_info='Same-day HD Zoom session recordings hosted on LMS (3 months access).',
            materials_info='Dedicated LMS facility with slides and Jupyter notebooks.',
            prerequisites='Basic Python programming.',
        )
        self.stm32_crash = Course.objects.create(
            title='STM32 Programming (Crash Course)',
            slug='stm32-programming-crash-course',
            duration_hours=12,
            fee='₹2,500/- (incl. GST)',
            timing='Mon–Thu • 12:00 PM – 3:00 PM IST',
            start_date='28–31 December 2026 (Monday–Thursday)',
            trainers='Kamal Kumar Mukiri',
            training_mode='Live Online via Zoom + LMS Portal',
            recordings_info='Same-day HD Zoom session recordings hosted on LMS (3 months access).',
            materials_info='Dedicated LMS facility with CubeIDE starter projects.',
            prerequisites='Basic C programming.',
        )

    def test_crash_courses_appear_first_in_slot_order_on_courses_tab(self):
        response = self.client.get(reverse('courses:list'))
        self.assertEqual(response.status_code, 200)
        first_group = response.context['course_groups'][0]
        self.assertEqual(first_group['title'], 'Year-End Crash Courses (28–31 Dec 2026)')
        self.assertEqual(
            [c.slug for c in first_group['courses']],
            [
                'agentic-ai-using-python-crash-course',
                'stm32-programming-crash-course',
                'rust-programming-crash-course',
            ],
        )
        self.assertContains(response, 'Live Zoom Meetings')
        self.assertContains(response, 'Recorded Videos')
        self.assertContains(response, 'LMS Facility')
        self.assertContains(response, 'Trainer: Kamal')
        self.assertContains(response, '₹2,500/- (incl. GST)')
        self.assertContains(response, '₹1,500/-')

    def test_crash_course_detail_shows_crash_metadata_and_fee(self):
        for course in (self.ai_crash, self.stm32_crash, self.rust_crash):
            response = self.client.get(reverse('courses:detail', args=[course.slug]))
            self.assertEqual(response.status_code, 200)
            self.assertContains(response, '4 Days (12 Hours)')
            self.assertContains(response, '₹2,500/- (incl. GST)')
            self.assertContains(response, '₹1,500/-')
            self.assertContains(response, 'Zoom + LMS + Recordings')
            self.assertContains(response, 'Kamal Kumar Mukiri')
            self.assertNotContains(response, 'Weekly Backup Session')
            self.assertNotContains(response, '4000/- + GST')

    def test_only_crash_courses_get_1500_student_fee(self):
        regular_course = Course.objects.create(
            title='Agentic AI - Learn by Examples',
            slug='agentic-ai-learn-by-examples',
            fee='7000/- + GST',
        )
        response = self.client.get(reverse('courses:detail', args=[regular_course.slug]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '4000/- + GST')
        self.assertNotContains(response, '₹1,500/-')


