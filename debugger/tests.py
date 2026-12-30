import json
from django.test import TestCase
from django.urls import reverse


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
