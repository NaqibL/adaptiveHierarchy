# scripts/pilot_text.py
from src.config import init_bigframes
from src.walk_single import walk_single_path, print_trace_simple

def run_text(
    text: str,
    *,
    doc_id: str = "adhoc-1",
    min_confidence: float = 0.35,
    min_gain: float = 0.03,
    cum_min_gain: float = 0.08,
    max_depth: int = 5,
    show_final_desc: bool = True,
):
    init_bigframes()
    result = walk_single_path(
        doc_id=doc_id,
        doc_text=text,
        min_confidence=min_confidence,
        min_gain=min_gain,
        cum_min_gain=cum_min_gain,
        max_depth=max_depth,
        debug=True,  # will print doc snippet + per-level descriptions
    )
    print_trace_simple(result, show_final_desc=True)
    return result

if __name__ == "__main__":
    # Example text (replace with your own)
    sample = (
        f"""
        The Battle of the Teutoburg Forest, also called the Varus Disaster or Varian Disaster (Latin: Clades Variana) by Roman historians, was a major battle fought between an alliance of Germanic peoples and the Roman Empire between 8 and 11 September 9 AD, possibly near modern Kalkriese.[8] Fighting began with an ambush by the Germanic alliance on three Roman legions being led by Publius Quinctilius Varus and their auxiliaries; the alliance was led by Arminius, a Germanic chieftain and officer of Varus's auxilia. Arminius had received Roman citizenship and a Roman military education, thus allowing him to deceive the Romans methodically and anticipate their tactical responses.

    Teutoburg Forest is considered one of the most important defeats in Roman history, bringing the triumphant period of expansion under Augustus to an abrupt end. It dissuaded the Romans from pursuing the conquest of Germania, and so can be considered one of the most important events in European history.[9]

    The provinces of Germania Superior and Germania Inferior, sometimes collectively referred to as Roman Germania, were established in northeast Roman Gaul, while territories beyond the Rhine remained independent. Retaliatory campaigns were commanded by Tiberius and Germanicus and enjoyed success, but the Rhine became the border between the Roman Empire and the rest of Germania. Rome then made no major incursion into Germania until Marcus Aurelius (r. 161–180) during the Marcomannic Wars.[10]

        Some of the descendants of the vassal kingdoms, like the Suebi (by suzerainty), that Augustus tried to create in Germania to expand the romanitas and the Empire, were the ones that invaded Rome in the fourth and fifth centuries.[11][12] 
        "Parties are ramping up their campaigns and polling shows a tight race.
        Geopolitical situation
Map showing the defeat of Publius Quinctilius Varus at Kalkriese
Invasions of Drusus I in 12–8 BC
Invasions of Tiberius and Lucius Domitius Ahenobarbus in c. 3 BC – AD 6

The Roman Republic expanded rapidly in the first century BC, most notably under Julius Caesar, who conquered most of western Europe and parts of the British Isles in the Gallic Wars (58–50 BC). These mostly were against the Gauls, but also included battles with various Germanic tribes.[13] Caesar twice crossed the Rhine river, but the engagements were inconclusive.[14][15] His conquests ended as Caesar's civil war (49–45 BC) drew near.[16]

Continental Europe was mostly neglected by Rome for the next two decades, as power struggles wracked the Republic. Troops previously garrisoned in Gaul were pulled out in 31 BC for the showdown between Octavian and Mark Antony at the Battle of Actium. The Gauls promptly rebelled, and Roman control was not regained until 28 BC.[17]

27 BC saw drastic change for both Gaul and Rome as a whole. The Roman Republic reorganized into the Roman Empire, with Octavian the first emperor. Octavian, now styled Augustus, aimed to solidify control of Gaul by dividing the region into three smaller provinces that emphasized the strategic importance of the Rhine valley. Troops were kept near the Rhine,[17] though policy towards the Germanic lands remains unclear. Two main theories exist. The first is that Augustus simply sought to cement the Rhine as the Northern border of the Empire; the second that the border was far more fluid, and that the troops were focused on maintaining order in the Empire more than on preventing Germanic intrusion. The Germanics operated with apparent impunity anyway, as exemplified by the crushing defeat in the Lollian disaster in 16 BC.[18]

The Lollian disaster prompted a reorganization of the legions in Gaul, which was completed by 12 BC, when Augustus sought finally to tame the Germanic tribes. He began by making his stepson Drusus I governor of Gaul. Drusus campaigned against the Germanics from 11–9 BC, earning a series of victories, despite considerable obstacles, before his untimely death in a riding accident in 9 BC. His elder brother and future emperor Tiberius was given command of Germany in 8 BC. Tiberius continued his brother's campaign against the Sugambri, extending de facto, if not de jure Roman rule, but he fell out of political favor and chose exile in 6 BC. He was, in turn, succeeded by Lucius Domitius Ahenobarbus, who had been consul in 16 BC. Ahenobarbus suppressed a number of local uprisings and then crossed the Elbe river, the first and last Roman general to do so. As the turn of the century approached, the Romans felt secure about Germany, reassured by thriving cross border trade and relative peace.[19]

In early AD 6, Legatus Gaius Sentius Saturninus[20][21] and Consul Legatus Marcus Aemilius Lepidus led a massive army of 13 legions and their entourage, totaling around 100,000 men (65,000 heavy infantry legionaries, 10,000–20,000 cavalrymen, archers, and 10,000–20,000 civilians) against Maroboduus,[22][23] the king of the Marcomanni, who were a tribe of the Suebi.[b]

However, Tiberius was then forced to turn his attention to the Bellum Batonianum, also known as the Great Illyrian Revolt, which broke out in the Balkan province of Illyricum. Led by Bato the Daesitiate,[25] Bato the Breucian,[26] Pinnes of Pannonia,[27] and elements of the Marcomanni, it lasted nearly four years. Tiberius had to stop his campaign against Maroboduus and recognise him as king[28] so that he could then send eight legions (VIII Augusta, XV Apollinaris, XX Valeria Victrix, XXI Rapax, XIII Gemina, XIV Gemina, XVI Gallica and an unknown unit)[29] to crush the rebellion in the Balkans.

After his return from Rome to Gaul, Arminius became a trusted advisor to Varus, the governor of the newly created Roman province of Germania,[30] even as he secretly constructed an alliance of Germanic peoples that had traditionally been enemies. These probably included the Cherusci,[22] Marsi,[22] Chatti,[22] and Bructeri.[22] These were some of the fifty Germanic tribes at the time.[31] Using the collective outrage over Varus' tyranny, insolence and cruelty to the conquered,[32] Arminius was able to unite the disorganized groups who had submitted to Rome, and maintain the alliance until the most opportune moment to strike.[33]
The Teutoburg Forest on a foggy and rainy day

Following Rome's transfer of forces to the Balkans, only three legions faced the Germanic tribesmen.[29] This was the opportunity for Arminius to defeat Varus.[28] While Varus was on his way from his summer camp west of the River Weser to winter quarters near the Rhine, he heard reports of a local rebellion; these had been fabricated by Arminius.[23] Edward Shepherd Creasy writes that "This was represented to Varus as an occasion which required his prompt attendance on the spot; but he was kept in studied ignorance of its being part of a concerted national rising; and he still looked on Arminius as his submissive vassal".[34] """
    )
    run_text(sample, doc_id="adhoc-election", min_confidence=0.35)
