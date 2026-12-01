from django.urls import path
from . import views

app_name = 'courses'

urlpatterns = [
    path('', views.CourseListView.as_view(), name='list'),
    path('signin/', views.google_signin, name='google_signin'),
    path('stm32-c-rust-automotive/', views.stm32_automotive_group, name='stm32_automotive_group'),
    path('stm32-c-rust-automotive/feedback/', views.stm32_group_feedback, name='stm32_group_feedback'),
    path('stm32-c-rust-automotive/feedback/verify/', views.stm32_group_feedback_verify, name='stm32_group_feedback_verify'),
    path('agentic-ai/', views.removed_course, name='removed_agentic_ai'),
    path('exploring-zephyr-using-stm32/book/', views.zephyr_book_index, name='zephyr_book_index'),
    path('exploring-zephyr-using-stm32/book/<path:subpath>', views.zephyr_book_serve, name='zephyr_book_serve'),
    path('stm32-firmware-development-with-c/book/', views.stm32_c_book_index, name='stm32_c_book_index'),
    path('stm32-firmware-development-with-c/book/<path:subpath>', views.stm32_c_book_serve, name='stm32_c_book_serve'),
    path('c-programming-professional/book/', views.c_professional_book_index, name='c_professional_book_index'),
    path('c-programming-professional/book/<path:subpath>', views.c_professional_book_serve, name='c_professional_book_serve'),
    path('professional-c-in-embedded-systems/book/', views.c_professional_book_index, name='c_professional_embedded_book_index'),
    path('professional-c-in-embedded-systems/book/<path:subpath>', views.c_professional_book_serve, name='c_professional_embedded_book_serve'),
    path('c_professional_book_index/', views.c_professional_book_index, name='c_professional_book_index_alias'),
    path('c_professional_book_index/<path:subpath>', views.c_professional_book_serve, name='c_professional_book_serve_alias'),
    path('embedded-rust-with-stm32/book/', views.stm32_rust_book_index, name='stm32_rust_book_index'),
    path('embedded-rust-with-stm32/book/<path:subpath>', views.stm32_rust_book_serve, name='stm32_rust_book_serve'),
    path('realization-of-rust-from-c/book/', views.rust_from_c_book_index, name='rust_from_c_book_index'),
    path('realization-of-rust-from-c/book/<path:subpath>', views.rust_from_c_book_serve, name='rust_from_c_book_serve'),
    path('basic-electronics-sensors-actuators/book/', views.electronics_sensors_book_index, name='electronics_sensors_book_index'),
    path('arm-cortex-m-architecture/book/', views.cortexm_book_index, name='cortexm_book_index'),
    path('arm-cortex-m-architecture/book/<path:subpath>', views.cortexm_book_serve, name='cortexm_book_serve'),
    path('visualise-stm32/book/', views.visualise_stm32_book_index, name='visualise_stm32_book_index'),
    path('visualise-stm32/book/<path:subpath>', views.visualise_stm32_book_serve, name='visualise_stm32_book_serve'),
    path('designing-embedded-systems-projects-stm32-ti-esp32/book/', views.embedded_projects_book_index, name='embedded_projects_book_index'),
    path('designing-embedded-systems-projects-stm32-ti-esp32/book/<path:subpath>', views.embedded_projects_book_serve, name='embedded_projects_book_serve'),
    path('designing-embedded-systems-projects/book/', views.embedded_projects_book_index, name='embedded_projects_book_index_alias'),
    path('designing-embedded-systems-projects/book/<path:subpath>', views.embedded_projects_book_serve, name='embedded_projects_book_serve_alias'),
    path('<slug:slug>/', views.CourseDetailView.as_view(), name='detail'),
    path('<slug:slug>/enroll/', views.enroll_course, name='enroll'),
    path('<slug:slug>/enroll/verify/', views.enroll_verify, name='enroll_verify'),
]
