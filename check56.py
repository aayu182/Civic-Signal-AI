import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pages.submit_complaint import show_page
print("CHECK5_PASS: submit_complaint OK")
from pages.all_complaints import show_page
print("CHECK6_PASS: all_complaints OK")
