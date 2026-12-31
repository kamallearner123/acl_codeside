import datetime
import json
from unittest.mock import patch
from django.core import mail
from django.core.cache import cache
from django.test import TestCase, override_settings
from django.urls import reverse
from .models import ToolFeedback


class RustStepDebuggerAndMemoryTests(TestCase):
    def test_rust_editor_page_renders_step_controls_and_contrast_css(self):
        response = self.client.get(reverse('debugger:rust_editor'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="stepRunBtn"')
        self.assertContains(response, 'id="stepBar"')
        self.assertContains(response, 'id="stepNextBtn"')
        self.assertContains(response, 'id="stepPrevBtn"')
        self.assertContains(response, 'id="stepSlider"')
        self.assertContains(response, '#ecfdf5 !important')
        self.assertContains(response, 'ownership-cat-grid')
        self.assertContains(response, 'memory-layout-grid')
        self.assertNotContains(response, 'Run with Miri')
        self.assertNotContains(response, 'id="miriToggle"')
        self.assertContains(response, 'id="verticalResizer"')
        self.assertContains(response, 'id="horizontalResizer"')
        self.assertContains(response, 'setupResizablePanes')
        self.assertContains(response, 'id="themeSelect"')
        self.assertContains(response, 'id="exampleExplanationBanner"')
        self.assertContains(response, 'id="exampleSearch"')
        self.assertContains(response, 'id="copyCodeBtn"')
        self.assertContains(response, 'id="snapshotPdfBtn"')
        self.assertContains(response, 'exportExecutionSnapshotPDF')
        self.assertContains(response, 'drawSnapshotArrows')
        self.assertContains(response, 'snap-arrow-svg')
        self.assertContains(response, 'TCP Echo Server & Client (Localhost)')
        self.assertContains(response, 'UDP Datagram Socket Send & Receive')
        self.assertContains(response, 'id="feedbackBtn"')
        self.assertContains(response, 'id="viewFeedbacksBtn"')
        self.assertContains(response, 'id="fbDpdpConsent"')
        self.assertContains(response, 'DPDP Act, 2023')
        self.assertNotContains(response, 'id="sponsorBtn"')
        self.assertNotContains(response, 'checkout.razorpay.com')
        self.assertContains(response, 'openExamplesModal')
        self.assertContains(response, 'Box Ownership Transfer (Heap Preserved)')
        self.assertNotContains(response, "exampleBtn.addEventListener('click', showExampleMenu)")

    def test_step_endpoint_traces_owned_borrowed_borrowed_mut_moved_stack_and_heap(self):
        code = """fn main() {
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
}
"""
        response = self.client.post(
            reverse('debugger:step_execute_code'),
            data=json.dumps({'code': code}),
            content_type='application/json',
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data['success'])
        self.assertEqual(data['mode'], 'step')
        self.assertGreaterEqual(len(data['steps']), 5)
        self.assertIn('x=42 r=42 msg=Hi Rust boxed=100 nums=[1, 2, 3, 4] s2=owned', data['stdout'])

        # Find the active step right before closing brace drops scope
        rich_step = None
        for st in reversed(data['steps']):
            mem = st.get('memory') or {}
            counts = mem.get('counts') or {}
            if counts.get('owned', 0) > 0 and counts.get('moved', 0) > 0:
                rich_step = st
                break

        self.assertIsNotNone(rich_step, 'Expected a step containing owned and moved variables')
        mem = rich_step['memory']
        cats = mem['categories']
        owned_names = {v['name'] for v in cats['owned']}
        borrowed_names = {v['name'] for v in cats['borrowed']}
        borrowed_mut_names = {v['name'] for v in cats['borrowed_mut']}
        moved_names = {v['name'] for v in cats['moved']}

        self.assertIn('boxed', owned_names)
        self.assertIn('nums', owned_names)
        self.assertIn('s2', owned_names)
        self.assertIn('r', borrowed_names)
        self.assertIn('x', borrowed_names)
        self.assertIn('r_mut', borrowed_mut_names)
        self.assertIn('msg', borrowed_mut_names)
        self.assertIn('s1', moved_names)

        # Verify Stack & Heap visualization blocks
        self.assertTrue(len(mem['stack']) >= 1)
        heap_owners = {h['owner'] for h in mem['heap']}
        self.assertTrue({'boxed', 'nums', 's2', 'msg'}.issubset(heap_owners))

        pointer_kinds = {p['kind'] for p in mem['pointers']}
        self.assertTrue({'heap', 'immutable', 'mutable', 'move'}.issubset(pointer_kinds))

    def test_step_endpoint_reports_compile_errors_cleanly(self):
        response = self.client.post(
            reverse('debugger:step_execute_code'),
            data=json.dumps({'code': 'fn main() { let x: i32 = "bad"; }'}),
            content_type='application/json',
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertFalse(data['success'])
        self.assertEqual(data['steps'], [])
        self.assertIn('mismatched types', data['stderr'])

    def test_step_endpoint_rejects_empty_code(self):
        response = self.client.post(
            reverse('debugger:step_execute_code'),
            data=json.dumps({'code': '   '}),
            content_type='application/json',
        )
        self.assertEqual(response.status_code, 400)

    def test_box_ownership_transfer_preserves_heap_allocation(self):
        code = """fn main() {
    let b1 = Box::new(100);
    let b2 = b1;
    let b3 = b2;
    println!("b3 = {}", b3);
}
"""
        response = self.client.post(
            reverse('debugger:step_execute_code'),
            data=json.dumps({'code': code}),
            content_type='application/json',
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data['success'])

        # Find the step where b3 owns the Box (after b1 -> b2 -> b3 moves)
        final_live = None
        for st in data['steps']:
            mem = st.get('memory') or {}
            owned_names = {v['name'] for v in mem.get('categories', {}).get('owned', [])}
            if 'b3' in owned_names:
                final_live = st
                break

        self.assertIsNotNone(final_live, 'Expected a step where b3 owns the moved Box')
        mem = final_live['memory']
        moved_names = {v['name'] for v in mem['categories']['moved']}
        self.assertIn('b1', moved_names)
        self.assertIn('b2', moved_names)
        heap_owners = {h['owner']: h for h in mem['heap']}
        self.assertIn('b3', heap_owners, 'Heap allocation must remain alive under new owner b3!')
        self.assertEqual(heap_owners['b3']['value'], '100')

    def test_home_dashboard_shows_new_year_banner_only_for_one_week(self):
        in_window = datetime.datetime(2027, 1, 2, 10, 0, tzinfo=datetime.timezone.utc)
        after_window = datetime.datetime(2027, 1, 8, 10, 0, tzinfo=datetime.timezone.utc)

        with patch('leetcode_clone.views.timezone.now', return_value=in_window):
            resp_active = self.client.get(reverse('home'))
            self.assertEqual(resp_active.status_code, 200)
            self.assertContains(resp_active, 'Happy New Year 2027')

        with patch('leetcode_clone.views.timezone.now', return_value=after_window):
            resp_expired = self.client.get(reverse('home'))
            self.assertEqual(resp_expired.status_code, 200)
            self.assertNotContains(resp_expired, 'Happy New Year 2027')

    @override_settings(EMAIL_BACKEND='django.core.mail.backends.locmem.EmailBackend')
    def test_tool_feedback_requires_dpdp_consent_saves_record_sends_emails_and_lists_safely(self):
        cache.clear()
        # 1. Missing DPDP consent must be rejected
        rejected = self.client.post(
            reverse('debugger:submit_tool_feedback'),
            data=json.dumps({
                'name': 'Arjun',
                'email': 'arjun@example.com',
                'category': 'Memory Visualization',
                'rating': 5,
                'message': 'Love the Python Tutor style Stack and Heap view!',
                'dpdp_consent': False,
            }),
            content_type='application/json',
        )
        self.assertEqual(rejected.status_code, 400)
        self.assertIn('DPDP Act, 2023', rejected.json()['error'])
        self.assertEqual(ToolFeedback.objects.count(), 0)
        self.assertEqual(len(mail.outbox), 0)

        # 2. With DPDP consent granted -> saved to DB, emailed, and returned in feedback list
        response = self.client.post(
            reverse('debugger:submit_tool_feedback'),
            data=json.dumps({
                'name': 'Arjun',
                'email': 'arjun@example.com',
                'category': 'Memory Visualization',
                'rating': 5,
                'message': 'Love the Python Tutor style Stack and Heap view!',
                'dpdp_consent': True,
            }),
            content_type='application/json',
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body['success'])
        self.assertEqual(body['total_count'], 1)
        self.assertEqual(ToolFeedback.objects.count(), 1)
        saved = ToolFeedback.objects.first()
        self.assertTrue(saved.dpdp_consent)
        self.assertIsNotNone(saved.dpdp_consent_timestamp)

        self.assertEqual(len(mail.outbox), 2)
        self.assertIn('Memory Visualization', mail.outbox[0].subject)
        self.assertIn('DPDP Act 2023 Consent: Granted', mail.outbox[0].body)
        self.assertIn('kamal@aptcomputinglabs.com', mail.outbox[0].to)
        self.assertIn('arjun@example.com', mail.outbox[1].to)

        # 3. View Feedbacks endpoint lists the saved record without leaking private email
        list_resp = self.client.get(reverse('debugger:list_tool_feedbacks'))
        self.assertEqual(list_resp.status_code, 200)
        list_data = list_resp.json()
        self.assertEqual(list_data['total'], 1)
        self.assertEqual(list_data['avg_rating'], 5.0)
        self.assertEqual(list_data['feedbacks'][0]['name'], 'Arjun')
        self.assertEqual(list_data['feedbacks'][0]['message'], 'Love the Python Tutor style Stack and Heap view!')
        self.assertNotIn('email', list_data['feedbacks'][0])

    def test_tool_feedback_rejects_invalid_email(self):
        response = self.client.post(
            reverse('debugger:submit_tool_feedback'),
            data=json.dumps({
                'name': 'Test',
                'email': 'not-an-email',
                'message': 'hi',
                'dpdp_consent': True,
            }),
            content_type='application/json',
        )
        self.assertEqual(response.status_code, 400)

    def test_vec_mutations_reflect_at_every_step_in_heap_memory(self):
        from .services.rust_step_tracer import RustStepTracer

        code = """fn main() {
    let mut v = Vec::new();
    v.push(10);
    v.push(20);
    v[1] = 99;
    v.pop();
    println!("{:?}", v);
}
"""
        response = self.client.post(
            reverse('debugger:step_execute_code'),
            data=json.dumps({'code': code}),
            content_type='application/json',
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data['success'])

        vec_values = []
        for st in data['steps']:
            for h in st.get('memory', {}).get('heap', []):
                if h.get('owner') == 'v':
                    vec_values.append(h.get('value'))
        # Every single mutation must appear cleanly in order on the heap
        self.assertIn('Vec(size=0)', vec_values)
        self.assertIn('Vec(size=1) = {10}', vec_values)
        self.assertIn('Vec(size=2) = {10, 20}', vec_values)
        self.assertIn('Vec(size=2) = {10, 99}', vec_values)
        self.assertIn('Vec(size=1) = {10}', vec_values[vec_values.index('Vec(size=2) = {10, 99}'):])

        # Verify instrumentation fallback mode (used on servers without GDB) also tracks Vec mutations
        inst = RustStepTracer()._trace_with_instrumentation(code)
        self.assertTrue(inst['success'])
        inst_vals = [
            h.get('value')
            for st in inst['steps']
            for h in st.get('memory', {}).get('heap', [])
            if h.get('owner') == 'v'
        ]
        self.assertIn('Vec(size=0)', inst_vals)
        self.assertIn('Vec(size=1) = {10}', inst_vals)
        self.assertIn('Vec(size=2) = {10, 20}', inst_vals)
        self.assertIn('Vec(size=2) = {10, 99}', inst_vals)

    def test_vec_last_line_mutation_visible_before_exit(self):
        code = """fn main() {
    let mut v = vec![1, 2, 3];
    v.push(4);
}
"""
        response = self.client.post(
            reverse('debugger:step_execute_code'),
            data=json.dumps({'code': code}),
            content_type='application/json',
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data['success'])
        vec_values = [
            h.get('value')
            for st in data['steps']
            for h in st.get('memory', {}).get('heap', [])
            if h.get('owner') == 'v'
        ]
        self.assertIn('Vec(size=3) = {1, 2, 3}', vec_values)
        self.assertIn('Vec(size=4) = {1, 2, 3, 4}', vec_values)
