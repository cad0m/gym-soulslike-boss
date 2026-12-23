"""All the text shown in the game. Edit freely: Arabic / Darija is displayed correctly (right to left, joined letters)."""

BOSS_NAME = "مول الشفنجة"

INTRO = "دابا هذا أش غايعطيك؟ شوف كيداير!"  # 1.5 s at the start of the fight
PHASE2 = "سخنتي عليا؟ دابا تشوف!"  # boss reaches half HP

SLAM_TELL = "سفنجة سخونة!"  # slam tell starts (he will leap on you, or throw a hot sfenj)
SLAM = "هز!"  # the slam lands
QUAKE = "الأرض غادي تشق!"  # quake tell starts ("the ground is going to crack!")
LUNGE = "جاي عندك!"  # lunge tell starts
STRING = "ثلاثة بدرهم!"  # phase 2: three slams in a row ("three for a dirham")
RECOVER = "أوف..."  # his stun is over
PERFECT = "زلقتي عليه!"  # you slid through his lunge
STAGGER = "راسي كيدور!"  # you rolled through his lunge: he is stunned, hits count double
BURN = "كتحرق! ضربو!"  # 8 s without hurting him: you burn until you hit him
DRINK_PUNISH = "كتشرب قدامي؟!"  # you drink near him: he attacks at once
DRINK_SPILLED = "تكب ليك الزيت!"  # a hit while drinking spills the jug
DRINK_DONE = "بصحتك!"  # the drink is finished, the heal lands

VICTORY = "ربحتي! زيت العطاوية ما كيتغلبش"
DEATH = "دابا هذا أش غايعطيك؟ شوف كيداير!"

MONEY_PER_HIT = 10  # damage counter shows -10 DH per hit
CURRENCY = "DH"
