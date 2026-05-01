"""
fit_debug.py

Prints all messages and field names in a FIT file.
Useful for figuring out where Polar stores RR intervals.
"""

from fitparse import FitFile

filepath = "/home/haris/COGSCI/Soundbr/Data/BearAthens_2025-07-08_20-50-10_RR.fit"

fitfile = FitFile(filepath)

for msg in fitfile.get_messages():
    print(f"\nMessage: {msg.name}")
    for field in msg:
        print(f"  {field.name} = {field.value}")
