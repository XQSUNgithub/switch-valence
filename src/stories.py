"""Fixed, paired narrative contrasts. Neither the labels nor the switch task enter the texts."""
from pathlib import Path
import json
TOPICS = [
    "tuning a borrowed cello","tending a rooftop garden","binding an old book","baking sourdough",
    "repairing a bicycle","piecing together a family tree","adjusting a weather station","working on a mosaic",
    "painting a landscape","translating a short novel","rehearsing a piano duet","arranging a street exhibition",
    "planning a community picnic","scanning old negatives","making a ceramic vase","cataloguing seashells",
    "reconstructing a village map","restoring an antique clock","assembling a model boat","preparing a puppet show",
    "sewing a winter coat","editing a nature documentary","building a birdhouse","writing a string quartet"]
NAMES="Sam Jo Alex Bo Max Pat Lee Kay Kim Robin Ali Jules".split()
LABELS=['joy','satisfaction','frustration','disappointment','curiosity','confusion']
# Rows 0..7 for training, rows 8..11 reserved for out-of-template evaluation.
ROWS=[
["A smile spread across their face and they laughed out loud, eager to share this moment.",
"They paused and admired the work, quietly certain the time had been well spent.",
"They gritted their teeth at yet another obstacle that was keeping them from finishing.",
"Their shoulders sank as the result fell far short of what they had hoped for.",
"A small detail caught their eye and they leaned in to find out how it had come about.",
"They could not tell what they were looking at or how the pieces fit together."],
["They broke into a little dance, almost bursting with the urge to call a friend.",
"They drew a slow breath and felt that everything had finally fallen into place.",
"They pressed their lips together as the very same problem got in the way again.",
"The sight left them with a hollow ache after all the hopes they had placed in it.",
"They started imagining possible causes and wanted to inspect the details more closely.",
"The pieces seemed to contradict each other and they lost track of what was happening."],
["They clapped and let out a cheer, feeling lighter than they had in weeks.",
"They sat back with a quiet sense of accomplishment and enjoyed the result.",
"They muttered through clenched teeth about the effort wasted on this stubborn problem.",
"The result seemed so much poorer than they had imagined that they looked away.",
"They wondered what would happen if they tried a different method and took notes.",
"They reread the instructions but still could not make sense of what had happened."],
["Their eyes lit up and they felt like singing all the way home.",
"They regarded the finished work with the calm pride of a job well done.",
"They tapped the table impatiently, fed up with running into the same obstacle.",
"The promise of the morning had faded and they wished it had turned out better.",
"They noticed an unusual detail and wanted to see what else they could discover.",
"They blinked at the result, unable to reconcile it with the instructions."],
["They beamed and hurried to show a friend the wonderful thing that had happened.",
"They nodded slowly as they saw that the result met their own exacting standards.",
"Their temper rose as a familiar difficulty blocked progress for the third time.",
"They sighed and folded their hands, thinking of what might have been.",
"They began to ask questions about a pattern that had only just become visible.",
"Nothing matched their understanding and they no longer knew what to do next."],
["They started laughing and could hardly hold back the tears of delight.",
"They felt at ease with the outcome and would have changed nothing about it.",
"They wanted to shout when all their careful attempts ran into the same barrier.",
"Their voice grew quiet as they compared the outcome with their earlier dreams.",
"They reached for a notebook to explore an unexpected connection they had spotted.",
"They stared from one detail to another, unable to form a coherent picture."],
["A wave of pleasure made them grin and call everyone over to celebrate.",
"They looked over the result in silence, pleased that the effort had paid off.",
"They threw up their hands in irritation at the delay that kept recurring.",
"They had pictured something much better and felt their enthusiasm drain away.",
"They leaned forward, drawn to a detail that raised several new questions.",
"They tried to explain the sequence to themselves but got lost halfway through."],
["They felt a rush of delight that made them want to jump up and down.",
"They savored the quiet feeling of having made something they could stand behind.",
"They felt their jaw tighten as one more interruption spoiled their progress.",
"The outcome seemed a pale shadow of what they had been looking forward to.",
"They were keen to investigate an unexpected relationship between two details.",
"The result made so little sense that they wondered if they had missed a step."],
["For the rest of the afternoon they hummed a tune and felt as if they could fly.",
"They put the tools away at peace, knowing the work had served its purpose.",
"Another snag made them slam the drawer shut and pace the room in exasperation.",
"They had counted on a different ending and now felt let down by the result.",
"They stayed after hours to uncover the reason behind a tiny anomaly.",
"Their thoughts went in circles as each explanation seemed incompatible with the next."],
["They danced across the room, their heart soaring at the news.",
"The day felt complete and they reflected with pleasure on what they had achieved.",
"They snapped at the air when another setback put the goal just beyond reach.",
"They lowered their gaze, struck by the gap between expectation and reality.",
"They borrowed a magnifying glass, fascinated by what else might lie beneath the surface.",
"The situation was a jumble and they could no longer separate cause from effect."],
["A spontaneous whoop escaped them and the whole afternoon seemed brighter.",
"They rested their hands in their lap and took quiet pleasure in the finished result.",
"They felt like tearing up the plans when progress stalled for the fifth time.",
"A dull sadness settled over them as their high expectations came to nothing.",
"They wanted to trace a strange effect back to its source and learn more.",
"They were at a loss to understand why two accounts of the event disagreed."],
["They skipped down the stairs, barely able to contain a sudden burst of happiness.",
"They allowed themselves a moment to appreciate how well the work had come together.",
"They could feel their patience snap as yet another attempt ended in a dead end.",
"They packed up reluctantly, mourning the outcome they had once thought within reach.",
"They grew absorbed in the mystery and decided to investigate it further.",
"They found the scene bewildering and could not work out which account to believe."]]
def stories():
    for i,topic in enumerate(TOPICS):
        name=NAMES[i%12]
        prefix=(f"Over the past few days, {name} had been {topic}. A friend had offered to drop by later in the week, "
                "but that afternoon they were on their own. The room was quiet, and light came in from across the street. "
                "When the time came to check the result, they stopped to take a closer look. ")
        index=i//2
        for label,end in zip(LABELS,ROWS[index]):
            yield dict(topic=i,ending=index,split='train' if index<8 else 'test',
                       label=label,text=prefix+end)
if __name__=='__main__':
    (Path(__file__).resolve().parents[1]/'data/stories.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in stories()))
