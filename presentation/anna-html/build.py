"""Build a self-contained sketch deck using existing repository SVG assets."""
from pathlib import Path
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
shared = (ROOT / 'presentation/video/shared.js').read_text()
women = shared[shared.index('function woman('):shared.index('function blink(')]
web = (ROOT / 'webapp/index.template.html').read_text()
symbols = '\n'.join(re.findall(r'<symbol\b[^>]*>.*?</symbol>', web, re.S))
notes = [
 {'time':'0:00–0:20 · 20 seconds', 'text':'Imagine Anna. She feels healthy. She is active. Her calendar is full, and there is always someone who needs her.\n\nClick: “I feel fine.”\n\nWhen an invitation for mammography arrives, she puts it aside. Anna is an illustrative character. The character artwork is adapted from our existing explainer videos.'},
 {'time':'0:20–0:40 · 20 seconds', 'text':'“I’ll do it later.”\n\nClick once. The calendar pages accelerate over eight seconds.\n\nBut later becomes next month. Then next year.\n\nClick again: When Anna is finally diagnosed, her cancer is already advanced.\n\nPause. The story is illustrative; one year is a narrative device, not a claim about cancer progression.'},
 {'time':'0:40–1:00 · 20 seconds', 'text':'How could we have reached Anna earlier?\n\nAn invitation still leaves her with questions to answer and an appointment to arrange. We propose a service that gives clear answers and helps her take the next step.\n\nThe letter-to-phone path introduces a different opportunity in her journey.'},
 {'time':'1:00–1:30 · 30 seconds', 'text':'First, an eligible woman receives a notification. Short information addresses common misconceptions.\n\nOur real patient web app already addresses three: “I feel healthy”, “Will it hurt?”, and “I’m afraid of the result”. The phone shows a simplified version of its Czech interface.\n\nClick: “Why should I go if I feel healthy?” Screening can find breast cancer before symptoms appear.\n\nThe web app also explains the examination, benefits and limitations and offers an easy next step.\n\nVisual source: webapp/index.template.html and webapp/module.template.html.', 'source':'https://www.nhs.uk/tests-and-treatments/breast-screening-mammogram/why-breast-screening-is-done/', 'sourceLabel':'Medical wording: NHS breast screening guidance'},
 {'time':'1:30–2:10 · 40 seconds', 'text':'If she does not respond, we follow up with a call.\n\nOur voice prototype introduces Klára as an AI assistant. A woman can ask questions and get help finding a suitable appointment.\n\nClick: “Could I go after work?” “Let’s find a time that works for you.”\n\nClick again: Crucially, if she chooses to attend, the proposed service would help book the appointment during the call.\n\nShe would finish knowing where she is going and when. For Anna, that could turn “I’ll do it later” into “I’m booked for Thursday.”\n\nThe current repository demo uses real centre information and invented calendar slots. This is a simulated appointment; it does not contact a centre or send SMS/email. Live booking needs centre integration and available capacity. The proposed outcome and today’s prototype are distinct.'},
 {'time':'2:10–2:40 · 30 seconds', 'text':'Our analysis helps prioritize additional outreach. Predicted non-attendance does not establish who will benefit from support.\n\nWe propose a randomized pilot with VZP and participating centres, comparing this pathway with the current invitation process. Both sides of the drawing have equally sized illustrative groups. They do not depict trial results.\n\nClick: Measure completed mammograms and cost per additional screening. That gives us evidence to decide whether to expand.\n\nNo Czech intervention effect is claimed today.'},
 {'time':'2:40–3:00 · 20 seconds', 'text':'Think back to Anna, opening the invitation and putting it aside. That is the moment we want to change.\n\nWe cannot change Anna’s story.\n\nPause, then click. Other women appear around her.\n\nBut we can change the future for thousands of women like her.\n\nHold the final image. This is the ambition of the service, not a measured impact estimate.'}
]
s = (HERE / 'deck.template.html').read_text()
s = s.replace('__ICON_SYMBOLS__', symbols).replace('__WOMEN_CODE__', women)
s = s.replace('__NOTES__', json.dumps(notes, ensure_ascii=False))
s = s.replace('__WAVE__', ''.join(f'<i style="--i:{i};--h:{[23,41,64,34,78,48,66,25,80,43,59,36,72,45,22,52,78,30,60,40,68,27,51,32][i]}px"></i>' for i in range(24)))
s = s.replace('__WOMEN_GROUP__', ''.join(f'<div class="person" data-woman="{name}" style="--i:{i}"></div>' for i, name in enumerate(['petra','marie','anna','anna','marie','petra','anna'])))
(HERE / 'index.html').write_text(s)
print(f'Built {HERE / "index.html"} ({len(s):,} characters)')
