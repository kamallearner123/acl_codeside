from django.db import migrations


def fix_professional_c_book_links(apps, schema_editor):
    Course = apps.get_model('courses', 'Course')
    for course in Course.objects.filter(description__contains='/courses/c_professional_book_index/'):
        course.description = course.description.replace(
            '/courses/c_professional_book_index/',
            '/courses/professional-c-in-embedded-systems/book/',
        )
        course.save(update_fields=['description'])


def reverse_fix(apps, schema_editor):
    pass


class Migration(migrations.Migration):

    dependencies = [
        ('courses', '0010_update_professional_c_schedule'),
    ]

    operations = [
        migrations.RunPython(fix_professional_c_book_links, reverse_fix),
    ]
