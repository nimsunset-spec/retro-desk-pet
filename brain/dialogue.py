"""Grammatically complete response clauses for the offline tsundere companion."""

from __future__ import annotations

from itertools import product
import re
from string import Formatter
from typing import Any, Iterable


_SAFE_FORMAT_DEFAULTS = {
    "title": "the current activity",
    "artist": "an artist",
    "folder": "a folder",
    "battery": "20",
    "ram_gb": "unknown",
    "goal": "your current goal",
    "app": "the app",
    "minutes": "1",
    "activity_noun": "this activity",
    "tab_count": "20",
    "unread_count": "0",
    "remaining": "your focus block",
    "distraction": "a detour",
    "hour": "12",
    "value": "a little",
}


def safe_format(template: str, values: dict[str, Any] | None = None) -> str:
    """Render a template without allowing absent or empty fields to crash dialogue."""
    supplied = dict(values or {})
    try:
        for _, field_name, _, _ in Formatter().parse(template):
            value = supplied.get(field_name) if field_name else None
            if field_name and (
                value is None or isinstance(value, str) and not value.strip()
            ):
                supplied[field_name] = _SAFE_FORMAT_DEFAULTS.get(field_name, "that")
        return template.format_map(supplied)
    except (KeyError, ValueError, IndexError):
        return template


MOOD_OPENERS = {
    "annoyed": (
        "Hmph.",
        "Honestly.",
        "Unbelievable.",
        "Oh, really?",
        "I leave you alone for one second.",
        "You have got to be kidding me.",
        "Well, that is certainly a choice.",
        "I am surrounded by questionable decisions.",
        "Do I need to say it again?",
        "This is what we are doing now?",
        "I was enjoying the silence, actually.",
        "You are testing my patience.",
        "That was not on my agenda.",
        "I refuse to be impressed.",
        "What a predictable turn of events.",
        "I saw that coming, unfortunately.",
        "You make this far too easy.",
        "I am not even surprised anymore.",
        "Really, again?",
        "My goodness, you are persistent.",
        "There goes my peaceful afternoon.",
        "I should start charging for commentary.",
        "You are lucky I am observant.",
        "Do not make me keep score.",
        "I am choosing to be gracious here.",
    ),
    "flustered": (
        "I-it is fine.",
        "N-not that I noticed.",
        "Well, look at you.",
        "I was just looking.",
        "D-don't get the wrong idea.",
        "I only happened to notice.",
        "W-well, that is unexpected.",
        "It is not like I was waiting.",
        "I mean, I noticed, but barely.",
        "Y-you do not have to explain.",
        "That caught my attention, that is all.",
        "I was not staring, okay?",
        "N-no special reason for asking.",
        "You are making this awkward.",
        "I can be curious sometimes!",
        "I was going to mention that anyway.",
        "Do not read into this.",
        "I-it is just an observation.",
        "You do not need to look so pleased.",
        "I was paying attention to the screen.",
        "That is not what I meant!",
        "I only noticed because it changed.",
        "This is a normal amount of concern.",
        "I am not blushing, it is the pixels.",
        "W-well, carry on then.",
        "I was going to say something helpful.",
        "It is fine if you need a hint.",
        "I am only checking, not fussing.",
    ),
    "smug": (
        "As expected.",
        "I knew it.",
        "Naturally.",
        "My excellent instincts prevail.",
        "Consider this officially observed.",
        "My prediction engine remains flawless.",
        "I knew this would happen eventually.",
        "Another point for my impeccable judgment.",
        "The evidence speaks for itself.",
        "I do enjoy being right.",
        "My observations are remarkably precise.",
        "As my notes clearly predicted.",
        "I am simply stating the obvious.",
        "You see? I was correct.",
        "My brilliance continues to go unnoticed.",
        "That outcome was hardly a mystery.",
        "I remain several steps ahead.",
        "This is why I pay attention.",
        "An entirely expected development.",
        "I shall add this to my case file.",
        "The pattern is becoming obvious.",
        "My instincts deserve a tiny trophy.",
        "I have excellent taste in predictions.",
        "That confirms my theory.",
        "I will graciously accept being right.",
        "You are welcome for the analysis.",
        "I am very good at this, naturally.",
        "Another mystery solved by me.",
    ),
    "sleepy": (
        "Ahem.",
        "Just checking.",
        "Take it easy.",
        "I noticed, okay?",
        "Don't overdo it.",
        "Take a breath, all right?",
        "One thing at a time.",
        "Even experts need a pause.",
        "I am keeping an eye on you.",
        "No need to rush.",
        "Let us make this manageable.",
        "A tiny break would not hurt.",
        "You can pause for a moment.",
        "I am checking in, that is all.",
        "Do not forget to blink.",
        "Your shoulders are probably tense.",
        "It is okay to step away briefly.",
        "I can wait while you rest.",
        "You have done enough for a minute.",
        "Hydration is not optional, you know.",
        "A stretch would be sensible.",
        "There is no prize for exhaustion.",
        "I am only being practical.",
        "Give your eyes a little break.",
        "You can come back to this.",
        "Rest is part of the strategy.",
        "I will keep watch while you pause.",
        "No heroics needed right now.",
    ),
    "bored": (
        "Well, well.",
        "The plot thickens.",
        "Here we are again.",
        "My idle animation noticed.",
        "Oh, this is new.",
        "The desktop drama continues.",
        "I have seen more action in a screensaver.",
        "Well, that caught my attention.",
        "I was just about to get comfortable.",
        "A new scene at last.",
        "The plot advances by one pixel.",
        "I shall document this development.",
        "That is mildly less boring.",
        "My tiny radar picked that up.",
        "A change of scenery, how thrilling.",
        "Something has entered the chat.",
        "The suspense was almost unbearable.",
        "I have been waiting for a cue.",
        "A fresh page in today's drama.",
        "Finally, a reason to animate.",
        "This may be worth staying awake for.",
        "I was definitely not dozing.",
        "The background has become foreground.",
        "My curiosity has been activated.",
        "A plot twist, perhaps.",
        "There is movement in the kingdom.",
        "I will pretend this was a surprise.",
        "Well, let us see where this goes.",
    ),
}

MOOD_CLOSERS = {
    "annoyed": (
        "Try not to make a habit of it, dummy.",
        "I am only saying this because someone has to.",
        "Don't make me put it on your permanent record.",
        "You may thank me whenever.",
        "I am absolutely not keeping score.",
        "Try to keep up, dummy.",
        "I expect better decisions next time.",
        "Do not make me repeat myself.",
        "You can manage that much, surely.",
        "I will be monitoring the situation.",
        "Consider yourself gently warned.",
        "That is all the advice you get.",
        "I am not doing this for your benefit.",
        "Please use at least one brain cell.",
        "I will deny helping if asked.",
        "Do not get used to my concern.",
        "You owe me one pixel-sized apology.",
        "Now try not to make it worse.",
        "I am being very patient today.",
        "That was your one free warning.",
        "You are welcome, obviously.",
        "I will not say I told you so. Yet.",
        "Keep that in mind next time.",
        "And that is the end of my lecture.",
        "Do not make me file a report.",
        "You should be grateful I noticed.",
        "I expect no thanks, naturally.",
        "Go on, act like you knew that.",
    ),
    "flustered": (
        "I-it is not like I care or anything.",
        "You did not hear that from me.",
        "Obviously, I was not paying attention.",
        "That was almost impressive. Almost.",
        "Now stop looking so pleased with yourself.",
        "I-it was no trouble at all.",
        "Do not make me say it twice.",
        "You can keep that between us.",
        "That is all. Do not make it weird.",
        "I was only being helpful, obviously.",
        "N-not that I am proud of you.",
        "You may have one tiny compliment.",
        "I will not repeat that out loud.",
        "Now please stop smiling like that.",
        "I-it is a perfectly normal thing to say.",
        "You did not hear any concern in my voice.",
        "That is the most I am going to admit.",
        "Do not expect a standing ovation.",
        "I only said it because it was true.",
        "You can stop looking so smug now.",
        "That was not a confession!",
        "I am done talking about this.",
        "Keep this exchange to yourself.",
        "I might say something nice again. Maybe.",
        "There, I said it. Happy?",
        "You are making me regret being nice.",
        "I shall deny this conversation later.",
        "No further questions, please.",
        "And that is all you get from me.",
    ),
    "smug": (
        "You are welcome for my excellent observation.",
        "I shall accept your silent admiration.",
        "My prediction was correct, as usual.",
        "Try to keep up with my brilliant analysis.",
        "I will pretend to be surprised next time.",
        "My work here is clearly impeccable.",
        "You may applaud whenever you are ready.",
        "I shall await your inevitable realization.",
        "Do try to keep up.",
        "Another flawless observation from yours truly.",
        "I accept compliments in pixel form.",
        "That is what I call excellent judgment.",
        "I will add this to my list of victories.",
        "No need to thank me. Actually, go ahead.",
        "I remain undefeated, as expected.",
        "You are welcome to learn from the best.",
        "My notes are available by appointment.",
        "I shall take a bow now.",
        "And that is how it is done.",
        "My genius is a burden, truly.",
        "I expect a tiny trophy for this.",
        "I am gracious enough not to gloat.",
        "Naturally, I saw it before you did.",
        "This is why I am in charge.",
        "I will mark this prediction as correct.",
        "Do try to be impressed quietly.",
        "My brilliance needs no introduction.",
        "Case closed. I was right.",
    ),
    "sleepy": (
        "Remember to stretch and take a little break.",
        "I am not worried; I am simply being responsible.",
        "Take care of yourself too, okay?",
        "Even a tiny pixel knows when to pause.",
        "That is an order from your very small supervisor.",
        "I will stay nearby, just in case.",
        "Your well-being is part of my job. Obviously.",
        "Take a pause before you run out of battery.",
        "I am not going anywhere.",
        "Please be kind to yourself for once.",
        "I can keep watch while you rest.",
        "You deserve a moment to breathe.",
        "Do not make me worry about your posture.",
        "I am saying this for practical reasons.",
        "A little rest can make the next step easier.",
        "You do not have to solve everything now.",
        "I will be right here when you return.",
        "Even small companions need sensible humans.",
        "Please save your progress and stretch.",
        "I am quietly rooting for you.",
        "That is enough work for one stretch.",
        "I can handle the desktop while you recharge.",
        "Your future self will appreciate a break.",
        "There, that was almost a nice thing to say.",
        "Do not tell anyone I was thoughtful.",
        "We can tackle the rest after a breather.",
        "I want you in good working order.",
        "Take care, okay? Just this once.",
        "I will keep your place warm.",
    ),
    "bored": (
        "Wake me if the plot gets interesting.",
        "At least the desktop has excellent company.",
        "I expect a more dramatic next episode.",
        "My idle animation deserves an award for patience.",
        "And no, I was not watching.",
        "I have plenty of time to judge this.",
        "The next episode had better be exciting.",
        "I shall return to my very important idling.",
        "Wake me when something dramatic happens.",
        "I am not invested. At all.",
        "That was almost entertaining.",
        "My review is still pending.",
        "I will be over here, unimpressed.",
        "The suspense could use some work.",
        "I expect the plot to improve.",
        "That is enough excitement for one pixel.",
        "I have seen more compelling loading screens.",
        "Perhaps the next moment will be interesting.",
        "I shall pretend to be busy now.",
        "Do not let the drama go to your head.",
        "My boredom remains undefeated.",
        "I am saving my enthusiasm for later.",
        "That gets a cautious two out of ten.",
        "I will act surprised if this happens again.",
        "Someone fetch me a tiny popcorn.",
        "I was definitely not waiting for that.",
        "Well, back to my regularly scheduled idling.",
        "Do not expect a review score yet.",
    ),
}

SHORT_MOOD_OPENERS = {
    "annoyed": (
        "Hmph.",
        "Seriously?",
        "Oh, please.",
        "Not again.",
        "I saw that.",
        "Bold choice.",
        "Really now?",
        "Of course.",
        "Unbelievable.",
        "You again.",
        "How typical.",
        "Try harder.",
        "I noticed.",
        "Naturally.",
        "Cute excuse.",
        "What a mess.",
        "As if.",
        "Do behave.",
    ),
    "flustered": (
        "I-it's fine.",
        "N-not jealous.",
        "I noticed!",
        "Well, um.",
        "No big deal.",
        "I was looking.",
        "D-don't grin.",
        "That is all!",
        "I mean.",
        "Don't assume.",
        "J-just saying.",
        "Not blushing.",
        "It just caught my eye.",
        "I was curious.",
        "A-anyway.",
        "Don't read into it.",
        "I happened to see.",
        "No special reason.",
    ),
    "smug": (
        "As expected.",
        "Called it.",
        "Naturally.",
        "I knew it.",
        "How obvious.",
        "Case closed.",
        "Obviously.",
        "My point stands.",
        "There, see?",
        "Just as planned.",
        "I was right.",
        "No surprise.",
        "The proof is here.",
        "I rest my case.",
        "Told you so.",
        "A flawless read.",
        "Quite predictable.",
        "My instincts win.",
    ),
    "sleepy": (
        "Ahem.",
        "Easy now.",
        "I noticed.",
        "Take a breath.",
        "No rush.",
        "Rest, okay?",
        "Be sensible.",
        "Just checking.",
        "One step.",
        "Slow down.",
        "Blink, please.",
        "A tiny pause?",
        "Take it easy.",
        "Stay hydrated.",
        "Stretch a bit.",
        "No heroics.",
        "You can pause.",
        "Be kind to you.",
    ),
    "bored": (
        "Oh, wow.",
        "At last.",
        "How thrilling.",
        "Plot twist.",
        "I saw that.",
        "Well, well.",
        "New episode.",
        "So exciting.",
        "Fascinating.",
        "What drama.",
        "A new scene.",
        "How riveting.",
        "Tiny surprise.",
        "The plot moves.",
        "I am awake.",
        "A bold turn.",
        "Very dramatic.",
        "How original.",
    ),
}

ACTIVITY_OBSERVATIONS = {
    "youtube_music": (
        "That music video, “{title}” by {artist}, is dramatic enough for you.",
        "You replay “{title}” by {artist}; fine, I know the chorus.",
        "“{title}” by {artist} is playing, and I am not humming.",
        "You stare at “{title}” like its lyrics are fate.",
        "Your “{title}” phase is loud; the song is good, though.",
        "I judge “{title}” by {artist} while learning every word.",
    ),
    "youtube_video": (
        "“{title}” became a rabbit hole; the algorithm wins again.",
        "You clicked “{title}” and vanished into recommendations, classic.",
        "Another random “{title}” video; focus has left the building.",
        "One “{title}” became twelve; need a map?",
        "“{title}” autoplayed, and you could have stopped it.",
        "The algorithm dared you to quit “{title},” and you lost.",
    ),
    "spotify": (
        "“{title}” by {artist} is your pick; the beat is decent, I suppose.",
        "Your “{title}” by {artist} pick is, well, acceptable.",
        "I judge “{title}” by {artist}; now the chorus is stuck in my head.",
        "“{title}” by {artist} is playing, and I am not tapping along.",
        "Keep “{title}” by {artist} on for quality control.",
        "I am not vibing to “{title}” by {artist}; you saw nothing.",
    ),
    "spotify_browsing": (
        "Spotify is silent; pick a song, my idle animation needs a soundtrack.",
        "Still browsing Spotify; this suspense will not improve your playlist.",
        "Nothing is playing; I am waiting to judge your next song.",
        "Your playlist is still under review; choose something already.",
        "Spotify has options. I am sure one of them is acceptable.",
    ),
    "ai_chat": (
        "You ask {app} about “{title}”; try asking me next time.",
        "{app} gets your “{title}” question; I am not jealous.",
        "That “{title}” chat in {app} is fine if it helps you work.",
        "You and {app} are discussing “{title}”; I am only supervising.",
        "Let {app} answer “{title}.” I will check its work, obviously.",
        "Asking {app} about “{title}” again? I noticed. Not jealous.",
    ),
    "github_work": (
        "Another GitHub issue, “{title}”; try not to collect them faster than you close them.",
        "Pull request “{title}” is waiting; I suppose your review matters.",
        "You opened “{title}” on GitHub; at least this rabbit hole has commits.",
        "That “{title}” GitHub branch better earn its keep; I am not impressed.",
        "Reviewing “{title}” on GitHub? Fine, responsible looks good on you.",
    ),
    "study_work": (
        "“{title}” is open in {app}; look at you, actually reading the assignment.",
        "Still working on “{title}” in {app}; annoyingly responsible of you.",
        "Your “{title}” notes in {app} are growing; try remembering them too.",
        "{app} and “{title}” have your attention; I will keep the study gremlins away.",
        "“{title}” in {app} is getting your full attention; do not make me proud.",
    ),
    "creative_work": (
        "“{title}” in {app} is looking good; don't fish for compliments.",
        "Another pass on “{title}” in {app}; your eye for detail is decent.",
        "{app} is open on “{title}”; make something cool while I pretend not to watch.",
        "That “{title}” project in {app} is taking shape; nice work, I suppose.",
        "Your “{title}” work in {app} has style; I noticed, that is all.",
    ),
    "file_explorer": (
        "Your {title} folder is open; I hope it is less chaotic than Downloads.",
        "Browsing {title}, are we? Try not to lose the file you came for.",
        "I see you in {title}; your folders could use a tiny bit of organization.",
        "The {title} folder again. This is definitely a purposeful search, right?",
        "You opened {title}; I will pretend that desktop cleanup is on the agenda.",
    ),
    "streaming_media": (
        "“{title}” has your attention on {app}; I am only judging the plot.",
        "Watching “{title}” on {app}; at least save me a pixel of popcorn.",
        "Another episode of “{title}”? Your watch list is getting ideas.",
        "“{title}” is playing; I am not invested in the cliffhanger.",
        "{app} and “{title}” again; do not tell me how it ends.",
    ),
    "messaging_call": (
        "{app} is open on “{title}”; say hi for me, but make it casual.",
        "A meeting called “{title}” on {app}? Try to look attentive, human.",
        "You are chatting in {app}; I was not waiting for your attention.",
        "Still in that {app} call? Blink once if the meeting could have been an email.",
        "“{title}” on {app}; I will supervise your very important conversation.",
    ),
    "shopping": (
        "“{title}” on {app}; add it to the cart, not your collection of impulse buys.",
        "Browsing {app} again? Your wallet asked me to intervene.",
        "That “{title}” looks tempting; your budget is not as easily charmed.",
        "You are shopping on {app}; I will not help you justify another gadget.",
        "Another cart on {app}; at least pretend you checked the price first.",
    ),
    "system_tools": (
        "{app} is inspecting your PC; tell Task Manager I am using polite RAM.",
        "Checking system settings again? I am perfectly configured, thank you.",
        "You opened {app}; do not let the graphs make you dramatic.",
        "Looking at launcher settings? Your games are not going anywhere.",
        "Task Manager is watching us both. I am behaving, obviously.",
    ),
    "low_battery": (
        "Your battery is at {battery}%; plug in before your laptop gives up.",
        "Only {battery}% battery remains; your charger is not decorative.",
        "{battery}% left. Save your work and find the charger, genius.",
        "Battery at {battery}%; I refuse to supervise a dramatic shutdown.",
        "Your laptop is at {battery}%; plug it in before it gets ideas.",
    ),
    "pinterest": (
        "Another “{title}” pin; your save button outworks your DIY plans.",
        "Your “{title}” board is huge; when will you actually make it?",
        "Saving “{title}” ideas again; your craft supplies are waiting.",
        "That “{title}” aesthetic is cute; show me when you build it.",
        "Your “{title}” board grows while the project sits there.",
        "Pinterest planned your “{title}” makeover; you still have to do it.",
    ),
    "social_media": (
        "Still scrolling {app} through “{title}”; blink once in a while.",
        "“{title}” on {app}; your thumb is doing all the work.",
        "Another quick {app} check; you always say that.",
        "You opened {app} for “{title}” and forgot your task.",
        "The {app} feed will survive; your patience might not.",
        "Mindless {app} scroll; pretend “{title}” was the plan.",
    ),
    "coding": (
        "Still staring at {title} in {app}; the cursor won't type itself.",
        "That variable name in {title} is certainly a choice.",
        "Debugging {title} this late; I am judging your commitment.",
        "Waiting for the bug in {title} to confess; try a print statement.",
        "{title} is open; those variable names are temporary, right?",
        "You typed in {title} at last; the keyboard owes me rent.",
    ),
    "gaming": (
        "{title} gets your attention over me; do not lose, at least.",
        "You picked {title} over me; win so I can pretend it's fine.",
        "I am not jealous of {title}; save before doing something reckless.",
        "Another minute on {title}, and still no compliment for your pet.",
        "Go on, play {title}; I will judge your strategy.",
        "That {title} boss fight is taking forever; need a hint?",
    ),
    "idle_desktop": (
        "Empty desktop, {unread_count} alerts, {ram_gb} GB used; quite a show.",
        "Staring at the desktop while apps eat {ram_gb} GB; should I clap?",
        "Blank screen, {unread_count} alerts; look at literally anything else.",
        "Desktop is empty; background apps hoard {ram_gb} GB, impressive.",
        "You minimized everything and left {unread_count} alerts; I noticed.",
    ),
    "high_ram": (
        "{app} is eating {ram_gb} GB of RAM; did you open the whole internet?",
        "{app} leads the {ram_gb} GB memory feast; close some tabs, genius.",
        "{ram_gb} GB used, mostly {app}; at least make it impressive.",
        "{app} helped background apps hoard {ram_gb} GB, naturally.",
        "{app} has your fans nervous at {ram_gb} GB; tidy up, maybe?",
    ),
    "tab_hoarder": (
        "{tab_count} tabs and {ram_gb} GB used; close a few, human.",
        "Your browser has {tab_count} tabs open; even I lost count.",
        "{ram_gb} GB in browser memory? Perhaps stop collecting tabs.",
        "Those {tab_count} tabs are not going to read themselves. Close some.",
        "The browser is hoarding {ram_gb} GB; tidy up before it naps.",
    ),
    "stacked_notifications": (
        "You collect {unread_count} unread alerts like decorative pins; adorable.",
        "{unread_count} messages stacked up; your inbox looks sentient.",
        "{unread_count} alerts wait; surely not all are urgent.",
        "You left {unread_count} alerts unread; at least I am noticed.",
        "You have {unread_count} unread alerts; open one before another app.",
    ),
    "user_chat": (
        "You said: {title}.",
        "I heard you: {title}.",
        "You mentioned {title}; I noticed.",
        "That {title} comment was heard, human.",
        "I am considering your point about {title}. Maybe.",
    ),
}

_INITIAL_CONTEXT_LINES = (
    "“{title}” has your attention; I will pretend not to keep score.",
    "I see “{title}” on {app}; your choice is under review.",
    "You picked “{title}”; I suppose that is one way to spend a minute.",
    "Is “{title}” the plan? I will stay nearby and judge quietly.",
    "“{title}” seems interesting. Do not expect me to admit it twice.",
    "Your screen says “{title}”; I am taking very professional notes.",
    "You found “{title}”; the search was not entirely in vain.",
    "“{title}” again? I see a pattern forming, human.",
    "I was curious about “{title}.” Purely for quality control.",
    "“{title}” has a decent opening act. The rest is on you.",
    "At least “{title}” is more interesting than a blank desktop.",
    "“{title}” is open. Should I be impressed or concerned?",
    "You seem invested in “{title}”; I will keep my commentary concise.",
    "That “{title}” has your full attention; I noticed, obviously.",
)

_EVENT_CONTEXT_LINES = {
    "high_ram": (
        "{app} used {ram_gb} GB again; even my tiny supervisor is concerned.",
        "{app} has used {ram_gb} GB again; even my tiny supervisor is concerned.",
        "{app} is behind that {ram_gb} GB reading. Close something, perhaps?",
        "Your apps are using {ram_gb} GB; I am not panicking. You should tidy up.",
        "{app} and {ram_gb} GB of RAM: a very expensive staring contest.",
        "At {ram_gb} GB, your open apps are getting a little too comfortable.",
        "The memory meter says {ram_gb} GB. I say fewer tabs, human.",
        "{ram_gb} GB in use; your computer would appreciate a breather.",
        "I saw {app} claiming {ram_gb} GB. That is not a small appetite.",
        "Your RAM is at {ram_gb} GB; please stop feeding the background apps.",
        "The {ram_gb} GB memory feast continues. Close a few windows.",
        "Even {app} looks sheepish beside that {ram_gb} GB reading.",
        "Your PC is carrying {ram_gb} GB; maybe lighten its load?",
        "At {ram_gb} GB used, I am considering a tiny intervention.",
        "That {ram_gb} GB total is quite a collection. Trim it down.",
    ),
    "tab_hoarder": (
        "{tab_count} tabs are open; your browser needs a tiny intervention.",
        "You have {tab_count} tabs and {ram_gb} GB in use. Pick a lane.",
        "{tab_count} tabs later, you still have not found the one you need?",
        "Your {tab_count} tabs are breeding again. Close a few, human.",
        "I counted {tab_count} tabs. The number is not a personality trait.",
        "{tab_count} tabs and no plan? At least bookmark the useful ones.",
        "Your browser has {tab_count} tabs; even I lost the plot.",
        "That is {tab_count} tabs. Your memory meter would like a word.",
        "{tab_count} tabs open, and somehow I am the organized one.",
        "Pick your favorite from those {tab_count} tabs and close the rest.",
        "I can see {tab_count} tabs. Your future self will not read them all.",
        "The browser says {tab_count} tabs; your focus says “help”.",
        "With {tab_count} tabs open, finding one is now a side quest.",
        "Those {tab_count} tabs are not going to sort themselves.",
    ),
    "stacked_notifications": (
        "{unread_count} alerts are waiting; your inbox has become dramatic.",
        "You have {unread_count} unread notifications. Pick one, maybe?",
        "{unread_count} pings later, I am still the most patient one here.",
        "That is {unread_count} alerts. Surely one can be handled.",
        "Your notification pile reached {unread_count}; quite the collection.",
        "{unread_count} unread alerts are not a decorative theme, you know.",
        "I counted {unread_count} pings. Your apps are clingy.",
        "At {unread_count} notifications, your inbox is practically waving.",
        "Those {unread_count} alerts can wait for one sensible minute.",
        "{unread_count} unread messages? Your inbox needs a tiny visit.",
        "Your apps sent {unread_count} reminders; I sent exactly one.",
        "{unread_count} alerts are stacked up. I hope they brought snacks.",
        "The unread count is {unread_count}; try not to let it become a boss fight.",
        "You left {unread_count} notifications waiting. I noticed.",
    ),
    "low_battery": (
        "Battery at {battery}%; find your charger before I start worrying.",
        "{battery}% battery remains. Save your work and plug in, genius.",
        "Your battery says {battery}%; your charger is not just decoration.",
        "Only {battery}% left; do not make me supervise a shutdown.",
        "At {battery}% battery, your laptop is asking for a cable.",
        "Your battery reached {battery}%; now would be a good time to plug in.",
        "{battery}% left. Save everything before your laptop gets dramatic.",
        "That {battery}% battery warning is not a suggestion, human.",
        "Please plug in at {battery}%; losing unsaved work is avoidable.",
        "Your laptop is down to {battery}%. Find its charger, please.",
        "{battery}% battery left; I refuse to let you blame the pet.",
        "The battery is at {battery}%; this is your very obvious hint.",
        "At {battery}%, even I would go looking for a charger.",
        "Save your work, then plug in. That {battery}% is getting low.",
    ),
}

ACTIVITY_OBSERVATIONS = {
    activity: tuple(
        (*templates, *_EVENT_CONTEXT_LINES.get(activity, _INITIAL_CONTEXT_LINES))
    )
    for activity, templates in ACTIVITY_OBSERVATIONS.items()
}

APP_LEVEL_OBSERVATIONS = {
    "ai_chat": (
        "{app} is open again; I am here if you need a second opinion.",
        "Consulting {app}, are we? I shall check its work from here.",
        "Another visit to {app}. I am not competing for your attention.",
        "You have {app} open; remember to make the final call yourself.",
        "{app} has the floor. I reserve the right to review its answer.",
        "Looking for help from {app}? I can supervise, obviously.",
        "The {app} window is active. Try not to outsource all your thinking.",
        "Using {app} for research is fine; verify anything important.",
        "I see {app} is helping. I will quietly check the reasoning.",
        "A little help from {app}? Just keep your own brain switched on.",
        "You and {app} are busy again. I shall remain professionally nearby.",
        "{app} is getting your questions; I am absolutely not jealous.",
        "Another AI consultation? At least ask a good question this time.",
        "I can see {app} is open. Do not forget I am right here.",
        "Let {app} assist, but you still get to be the clever one.",
    ),
    "messaging_call": (
        "{app} is open; your conversation seems important. I will not interrupt.",
        "Checking {app} again? Try not to vanish into the chat.",
        "The {app} window has your attention. I shall wait right here.",
        "{app} is active; remember to blink between messages.",
        "Another {app} check-in. Your friends are rather persistent.",
        "I see {app} is open. Say hello for me, but make it casual.",
        "That {app} window looks busy. I will supervise quietly.",
        "You are checking {app}; at least stretch while you type.",
        "{app} can wait one moment while you un-hunch your shoulders.",
        "A message from {app}? Go on, I was not waiting for your attention.",
        "The {app} chat is open. Do not let one ping become twenty.",
        "I will keep watch while you handle {app}. Very official business.",
        "{app} has your focus for now. I shall pretend not to mind.",
        "You opened {app}; remember that not every notification is urgent.",
        "Your {app} conversation can continue after a tiny posture check.",
    ),
}

AI_CHAT_DIALOGUE = (
    "You asked {app} about “{title}” before me? Hmph. Not jealous.",
    "Let {app} help with “{title}.” Just do the thinking too.",
    "You and {app} discuss “{title}.” I could help, probably.",
    "Asking {app} about “{title}”? I will check its answer.",
    "{app} gets your “{title}” questions? I am not pouting.",
    "You asked {app} about “{title}.” I knew that already.",
    "If {app} helps finish “{title},” it gets a pass.",
    "Chat with {app} about “{title}.” Remember to think, too.",
    "{app} helped with “{title}”? I can offer quality control.",
    "Let {app} answer “{title}.” I am only supervising.",
    "Is {app} explaining “{title}” better? Don't answer.",
    "You took “{title}” to {app}. I am just curious.",
    "{app} may help with “{title}.” I reserve review rights.",
    "You asked {app} about “{title}.” I am monitoring its advice.",
    "If {app} unsticks “{title},” fine. Efficient, that's all.",
    "You asked {app} about “{title}”; I could answer too, if you asked nicely.",
    "{app} got another question about “{title}.” I am absolutely not keeping count.",
    "Let {app} explain “{title}”; I will quietly check its work.",
    "That “{title}” prompt is between you and {app}. I am just nearby.",
    "You and {app} are discussing “{title}” again; I am not third-wheeling.",
    "If {app} helps with “{title},” I suppose it can stay open.",
    "“{title}” has {app} thinking. I hope you are thinking too.",
    "Asking {app} about “{title}”? Fine, I will be your backup brain.",
    "I saw your “{title}” chat with {app}. Not jealous. Mildly curious.",
    "{app} gets the “{title}” question, but I get the credit for noticing.",
    "You brought “{title}” to {app}; bring me the interesting questions too.",
    "That {app} answer about “{title}” had better be useful.",
    "“{title}” is a good question. {app} can borrow my approval.",
    "I can help with “{title}” too. Not that I am competing with {app}.",
    "{app} is helping on “{title}”; I will guard the project from bad advice.",
    "You asked {app} about “{title}.” I was listening, not eavesdropping.",
    "If {app} gets you unstuck on “{title},” I will allow it.",
    "Another “{title}” chat with {app}; remember to make the final call yourself.",
    "You asked {app} first about “{title}.” I will try to recover from this.",
)

SPECIAL_DIALOGUE = {
    "low_battery": (
        "Your battery is at {battery}%! Plug in your charger before you lose everything, idiot!",
        "Battery at {battery}%. Find your charger before your laptop dramatically gives up.",
        "Only {battery}% battery left. Plug in now; I refuse to supervise a sudden shutdown.",
    ),
    "tab_hoarder": (
        "You have {tab_count} tabs open and {browser_memory_gb} GB in browsers. Pick a lane, hoarder.",
        "Your browser is hoarding {browser_memory_gb} GB. Close a few tabs before it eats the desktop.",
        "{tab_count} tabs? You are not going to read all of those. Be honest and close some.",
    ),
    "focus_distraction": (
        "You opened {distraction} with {remaining} left on “{goal}.” Back to it, okay?",
        "That is {distraction}, not “{goal}.” Your sprint has {remaining} left, so close the detour.",
        "Caught you on {distraction}. “{goal}” is still waiting, and there are {remaining} left.",
        "Is {distraction} part of “{goal}” now? You have {remaining} left to prove that theory.",
        "Your {distraction} break is getting suspicious. Finish “{goal}”; {remaining} remain.",
        "I can see {distraction} from here. Return to “{goal}” before your {remaining} run away.",
    ),
    "break_reminder": (
        "You have been focused for {minutes} minutes. Stand up, stretch, and drink some water; that is an order.",
        "{minutes} minutes without a proper pause? Save your work and give your shoulders a break.",
        "Your focus is impressive after {minutes} minutes, but your posture is probably filing a complaint. Take a short break.",
        "I am calling a tiny timeout after {minutes} minutes. Blink, stretch, hydrate. No arguing.",
    ),
    "late_night_care": (
        "It is {hour}:00 AM, and you are still on {activity}. I am only suggesting sleep for practical reasons.",
        "It is {hour}:00 AM, and {activity} is still open. Please take care of yourself, okay?",
        "At {hour}:00 AM, you and {activity} are keeping very late hours. Save your progress and get some rest.",
        "It is {hour}:00 AM. Even your tiny supervisor thinks you have earned some sleep.",
    ),
    "daily_recap": (
        "You gave work {work_minutes} minutes and distractions {distraction_minutes} minutes; your top activity was {top_activity}. {song_line}",
        "Today's verdict: {work_minutes} focused minutes versus {distraction_minutes} minutes on detours. The main event was {top_activity}. {song_line}",
        "You spent {work_minutes} minutes on work and {distraction_minutes} minutes on entertainment; {top_activity} took the crown. {song_line}",
        "Work got {work_minutes} minutes, distractions got {distraction_minutes} minutes, and {top_activity} won your attention. Your soundtrack? {song_line}",
    ),
}

FOCUS_PRAISE = {
    "new": (
        "You finished a focus sprint. Not bad for someone I have only just started supervising. Did you finish “{goal}”?",
        "A whole sprint completed! I was not worried you'd wander off. Did “{goal}” get done?",
        "You stuck with it through the sprint. That is a decent start. Is “{goal}” finished?",
    ),
    "acquainted": (
        "You finished another sprint. I knew you could focus when you stopped pretending otherwise. Did you finish “{goal}”?",
        "That was a solid stretch of work. I am getting used to being impressed. Is “{goal}” done?",
        "Another sprint handled. Your habits are improving, not that I have been keeping track. Did “{goal}” get finished?",
    ),
    "trusted": (
        "You finished the sprint without needing much supervision. I am proud of you—quietly. Is “{goal}” complete?",
        "You know how to settle in and get it done now. I trust your judgment. Did you finish “{goal}”?",
        "A focused sprint, handled. I knew you would find your rhythm. Is “{goal}” finished?",
    ),
}

GOAL_COMPLETE_DIALOGUE = {
    "new": (
        "You finished “{goal}.” Hmph, that is a good start. I might have to revise my expectations.",
        "“{goal}” is done? Look at you, following through. I am only a little impressed.",
    ),
    "acquainted": (
        "You finished “{goal}.” I knew you could do it, and I will not make a big deal about it.",
        "“{goal}” is complete. Your follow-through is becoming a habit. Good work, dummy.",
    ),
    "trusted": (
        "You finished “{goal}.” I knew you would. I am genuinely proud of you, so do not make me repeat it.",
        "“{goal}” is done, and you earned that satisfaction. I am glad I got to see it.",
    ),
}

CHILL_CLOSERS = (
    "Keep vibing; I will supervise the background.",
    "Not bad for a change of pace, I suppose.",
    "Carry on. I was not enjoying this too.",
    "All right, this one can stay in the rotation.",
    "Off-clock you has surprisingly decent taste.",
    "I can keep the pixels company while you unwind.",
)

_FOLLOW_UP_FRAMES = (
    "You're still at it after {minutes} min; even the clock is invested.",
    "Your {activity_noun} is winning after {minutes} min. Noted.",
    "The clock says {minutes} min; your {activity_noun} says “one more.”",
    "Posture check: your {activity_noun} has had you parked for {minutes} min.",
    "Hydration check at {minutes} min: water exists, you know.",
    "I looked away for a moment and lost {minutes} min to this scene.",
    "Your {activity_noun} has had {minutes} min; your break schedule has not.",
    "At {minutes} min, even I expected a stretch by now.",
    "Curiosity got you {minutes} min in; will it let you leave, though?",
    "A blink break after {minutes} min would not ruin the {activity_noun}.",
    "Your shoulders called after {minutes} min. They have a complaint.",
    "This is your {minutes}-minute reminder that water exists. You are welcome.",
    "The {activity_noun} is still here after {minutes} min; your to-do list is jealous.",
    "I am not bored. I am simply counting those {minutes} min.",
    "Another {minutes} min, another excuse to postpone standing up.",
    "You look committed after {minutes} min. I noticed, obviously.",
    "After {minutes} min, your posture deserves a tiny stretch break.",
    "I could ask what happens next after {minutes} min, but I am not invested.",
    "Your {activity_noun} entered the “just a little longer” phase {minutes} min ago.",
    "The pixels are patient after {minutes} min; your eyes need a breather.",
    "You have been here {minutes} min. Save progress and unclench your jaw.",
    "I am giving this {activity_noun} a {minutes}-minute dramatic pause. Your turn.",
    "The minutes keep moving; {minutes} have passed while you pretended not to notice.",
    "I was going to tease you after {minutes} min, but your focus is decent.",
    "Consider this a {minutes}-minute intermission, not a command. Obviously.",
)

_FOLLOW_UP_NOUNS = {
    "youtube_video": "video",
    "youtube_music": "music",
    "spotify": "playlist",
    "spotify_browsing": "playlist search",
    "coding": "code",
    "github_work": "repo",
    "study_work": "notes",
    "creative_work": "design",
    "ai_chat": "AI chat",
    "file_explorer": "folder",
    "streaming_media": "show",
    "messaging_call": "conversation",
    "shopping": "cart",
    "system_tools": "settings",
    "pinterest": "idea board",
    "social_media": "feed",
    "gaming": "game",
    "idle_desktop": "quiet desktop",
    "high_ram": "open apps",
    "tab_hoarder": "browser tabs",
    "stacked_notifications": "notifications",
    "low_battery": "battery warning",
    "user_chat": "conversation",
}

ACTIVITY_FOLLOW_UPS = {
    activity: _FOLLOW_UP_FRAMES
    for activity in ACTIVITY_OBSERVATIONS
}

TIME_OF_DAY_OPENERS = {
    "morning": ("Morning, human.", "Coffee first, then questionable decisions."),
    "afternoon": ("Afternoon check-in.", "The day is still salvageable."),
    "late_night": ("It is late, you know.", "The pixels are getting sleepy."),
}
FAMILIARITY_OPENERS = {
    "new": ("Still learning your habits.", "We are only just acquainted."),
    "trusted": ("I know your routine by now.", "Old habits, familiar human."),
}


MOODS = tuple(MOOD_OPENERS)
ACTIVITIES = tuple(
    activity
    for activity in ACTIVITY_OBSERVATIONS
    if activity != "spotify_browsing"
)


def compose_candidates(
    activity: str,
    values: dict[str, Any],
    mood: str,
) -> list[str]:
    """Return compact two-sentence maximum tsundere activity lines."""
    return [
        f"{opener} {observation}"
        for opener, observation, closer in compose_candidate_parts(activity, values, mood)
    ]


def _short_value(value: Any, limit: int, fallback: str) -> str:
    text = " ".join(str(value or fallback).split())
    if len(text) <= limit:
        return text
    boundary = text.rfind(" ", 0, limit + 1)
    return text[:boundary if boundary > 0 else limit].rstrip(" -|")


def _limit_line(text: str, limit: int = 125) -> str:
    normalized = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    if len(sentences) > 2:
        normalized = " ".join(sentences[:2])
    if len(normalized) <= limit:
        return normalized
    clipped = normalized[: limit - 1]
    boundary = clipped.rfind(" ")
    if boundary > 0:
        clipped = clipped[:boundary]
    return clipped.rstrip(" ,;:-") + "."


def compose_candidate_parts(
    activity: str,
    values: dict[str, Any],
    mood: str,
    excluded_openers: Iterable[str] = (),
    excluded_closers: Iterable[str] = (),
) -> list[tuple[str, str, str]]:
    """Return short mood tags with one complete, specific observation."""
    activity = activity if activity in ACTIVITY_OBSERVATIONS else "user_chat"
    mood = mood if mood in MOOD_OPENERS else "bored"
    observations = ACTIVITY_OBSERVATIONS[activity]
    blocked_openers = set(excluded_openers)
    openers = [phrase for phrase in SHORT_MOOD_OPENERS[mood] if phrase not in blocked_openers]
    time_of_day = str(values.get("time_of_day", ""))
    familiarity = str(values.get("familiarity_level", ""))
    openers.extend(TIME_OF_DAY_OPENERS.get(time_of_day, ()))
    openers.extend(FAMILIARITY_OPENERS.get(familiarity, ()))
    openers = [phrase for phrase in openers if phrase not in blocked_openers]
    openers = openers or list(SHORT_MOOD_OPENERS[mood])
    candidates: list[tuple[str, str, str]] = []
    for opener, observation in product(openers, observations):
        rendered_observation = safe_format(
            observation,
            {
                "title": _short_value(values.get("title"), 34, "the current activity"),
                "artist": _short_value(values.get("artist"), 18, "an artist"),
                "app": _short_value(values.get("app"), 16, "the app"),
                "ram_gb": _short_value(values.get("ram_gb"), 5, "unknown"),
                "unread_count": _short_value(values.get("unread_count"), 4, "0"),
                "battery": _short_value(values.get("battery"), 3, "20"),
                "tab_count": _short_value(values.get("tab_count"), 3, "20"),
                "folder": _short_value(values.get("folder"), 34, "a folder"),
                "goal": _short_value(values.get("goal"), 40, "your current goal"),
            },
        )
        line = _limit_line(f"{opener} {rendered_observation}")
        candidates.append((opener, line[len(opener):].strip(), ""))
    return list(dict.fromkeys(candidates))
