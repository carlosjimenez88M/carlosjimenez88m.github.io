"""Build the 210-item, 840-comparison English relational sensitivity benchmark.

Design:
  - 210 original English items: 70 roles, 70 order (35 temporal + 35 causal),
    70 condition (35 if-then converse + 35 only-if converse). Zero song lyrics.
  - Every item has two candidates (c1, c2) with the EXACT SAME multiset of words
    (Counter(tokens(c1)) == Counter(tokens(c2))), differing only in relation.
  - Every item has four queries (2 relational states x 2 paraphrase frames):
      q1_congruent:   means c1, mentions entities/clauses in c1's left-to-right order
      q1_incongruent: means c1, mentions entities/clauses in c2's left-to-right order
      q2_congruent:   means c2, mentions entities/clauses in c2's left-to-right order
      q2_incongruent: means c2, mentions entities/clauses in c1's left-to-right order
  - Result: 210 x 4 = 840 binary comparisons where:
      * Any unigram word-overlap scorer ties on all 840 comparisons -> 0.500 (tie-split)
      * Any surface-order scorer wins all 420 congruent and loses all 420 incongruent -> 0.500
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
OUT = HERE / "items.json"

# ---------------------------------------------------------------------------
# 1. ROLES (70 items): (subcategory, x, y, c1, c2, q1_cong, q1_incong, q2_cong, q2_incong)
# Note: c1 and c2 MUST have identical lowercase word multisets!
# ---------------------------------------------------------------------------
def make_role_transitive(sub, x, y, verb, tail, para_act_fmt, para_pas_fmt):
    """Build exact-same-word C1/C2 and 4 surface-balanced paraphrase queries."""
    c1 = f"{x} {verb} {y} {tail}." if tail else f"{x} {verb} {y}."
    c2 = f"{y} {verb} {x} {tail}." if tail else f"{y} {verb} {x}."
    q1_cong = para_act_fmt.format(a=x, b=y)
    q1_incong = para_pas_fmt.format(a=x, b=y)
    q2_cong = para_act_fmt.format(a=y, b=x)
    q2_incong = para_pas_fmt.format(a=y, b=x)
    return (sub, x, y, c1, c2, q1_cong, q1_incong, q2_cong, q2_incong)


ROLES_SPECS = [
    # --- agent_patient (30) ---
    ("agent_patient", "Elena", "Marcus", "audited", "after the merger",
     "{a} conducted a formal financial inspection of {b} following the merger.",
     "{b} underwent a formal financial inspection by {a} following the merger."),
    ("agent_patient", "Priya", "Daniel", "replaced", "as the release manager",
     "{a} took over the release manager post from {b}.",
     "{b} lost the release manager post to {a}."),
    ("agent_patient", "Hector", "Sofia", "interviewed", "for the security lead role",
     "{a} questioned {b} as a candidate for the security lead opening.",
     "{b} was questioned by {a} as a candidate for the security lead opening."),
    ("agent_patient", "Clara", "Owen", "defeated", "in the final chess match",
     "{a} beat {b} to win the last game of chess.",
     "{b} lost the last game of chess to {a}."),
    ("agent_patient", "Samir", "Hannah", "trained", "on the new billing console",
     "{a} taught {b} how to run the updated billing tool.",
     "{b} was taught by {a} how to run the updated billing tool."),
    ("agent_patient", "Victor", "Naomi", "hired", "to rebuild the search index",
     "{a} brought {b} onto the staff to reconstruct the search index.",
     "{b} was brought onto the staff by {a} to reconstruct the search index."),
    ("agent_patient", "Lydia", "Mateo", "nominated", "for the architecture board",
     "{a} put {b} forward as a candidate for the architecture board.",
     "{b} was put forward by {a} as a candidate for the architecture board."),
    ("agent_patient", "Gavin", "Brenda", "evaluated", "during the clinical review",
     "{a} assessed {b} throughout the clinical review.",
     "{b} was assessed by {a} throughout the clinical review."),
    ("agent_patient", "Amara", "Julian", "rescued", "from the stalled elevator",
     "{a} pulled {b} safely out of the stopped elevator.",
     "{b} was pulled safely out of the stopped elevator by {a}."),
    ("agent_patient", "Derek", "Ingrid", "photographed", "outside the courthouse",
     "{a} captured {b} on camera in front of the courthouse.",
     "{b} was captured on camera by {a} in front of the courthouse."),
    ("agent_patient", "Maya", "Felix", "coached", "before the investor pitch",
     "{a} prepared {b} ahead of the pitch to investors.",
     "{b} was prepared by {a} ahead of the pitch to investors."),
    ("agent_patient", "Rafael", "Tessa", "supervised", "during the overnight migration",
     "{a} oversaw {b} throughout the night migration.",
     "{b} was overseen by {a} throughout the night migration."),
    ("agent_patient", "Keiko", "Arthur", "sued", "over the breached contract",
     "{a} filed a lawsuit against {b} for breaking the agreement.",
     "{b} was taken to court by {a} for breaking the agreement."),
    ("agent_patient", "Nolan", "Carmen", "outbid", "for the warehouse lease",
     "{a} offered a higher price than {b} to win the warehouse rental.",
     "{b} lost the warehouse rental to a higher offer from {a}."),
    ("agent_patient", "Leila", "Simon", "mentored", "through the first residency year",
     "{a} guided {b} as an advisor during the opening year of residency.",
     "{b} was guided as an advisee by {a} during the opening year of residency."),
    ("agent_patient", "Trevor", "Diane", "escorted", "through the restricted lab",
     "{a} accompanied {b} inside the secure laboratory.",
     "{b} was accompanied inside the secure laboratory by {a}."),
    ("agent_patient", "Sonia", "Caleb", "interrupted", "during the budget briefing",
     "{a} cut {b} off while the budget was being presented.",
     "{b} was cut off by {a} while the budget was being presented."),
    ("agent_patient", "Martin", "Gloria", "promoted", "to principal engineer",
     "{a} elevated {b} into the principal engineer rank.",
     "{b} was elevated into the principal engineer rank by {a}."),
    ("agent_patient", "Aisha", "Bernard", "treated", "for the chemical burn",
     "{a} provided medical care to {b} after the chemical burn.",
     "{b} received medical care from {a} after the chemical burn."),
    ("agent_patient", "Oscar", "Miriam", "followed", "through the cargo terminal",
     "{a} trailed behind {b} across the freight terminal.",
     "{b} was trailed across the freight terminal by {a}."),
    ("agent_patient", "Rachel", "Peter", "dismissed", "from the advisory panel",
     "{a} removed {b} from a seat on the advisory panel.",
     "{b} was removed from a seat on the advisory panel by {a}."),
    ("agent_patient", "Tariq", "Valerie", "criticized", "during the postmortem",
     "{a} faulted {b} openly in the incident review.",
     "{b} was faulted openly by {a} in the incident review."),
    ("agent_patient", "Bianca", "Walter", "appointed", "to chair the safety committee",
     "{a} selected {b} to lead the safety committee.",
     "{b} was selected by {a} to lead the safety committee."),
    ("agent_patient", "Jonas", "Evelyn", "suspended", "pending the compliance inquiry",
     "{a} placed {b} on leave while the compliance inquiry ran.",
     "{b} was placed on leave by {a} while the compliance inquiry ran."),
    ("agent_patient", "Farah", "Edward", "briefed", "before the senate hearing",
     "{a} updated {b} with key facts ahead of the senate hearing.",
     "{b} was updated with key facts by {a} ahead of the senate hearing."),
    ("agent_patient", "Bruno", "Celine", "examined", "at the triage station",
     "{a} checked {b} medically at the triage desk.",
     "{b} was checked medically by {a} at the triage desk."),
    ("agent_patient", "Nora", "Grant", "commissioned", "to paint the station mural",
     "{a} contracted {b} to create the mural at the station.",
     "{b} was contracted by {a} to create the mural at the station."),
    ("agent_patient", "Darius", "Esther", "endorsed", "for the union presidency",
     "{a} publicly backed {b} to become union president.",
     "{b} was publicly backed by {a} to become union president."),
    ("agent_patient", "Linnea", "Gordon", "summoned", "to the emergency meeting",
     "{a} called {b} into the urgent meeting.",
     "{b} was called into the urgent meeting by {a}."),
    ("agent_patient", "Kieran", "Phoebe", "assisted", "during the database failover",
     "{a} helped {b} handle the database switchover.",
     "{b} was helped by {a} in handling the database switchover."),

    # --- dative_transfer (20) ---
    ("dative_transfer", "Nadia", "Omar", "handed the backup key to", "",
     "{a} gave {b} the spare key.",
     "{b} received the spare key from {a}."),
    ("dative_transfer", "Leo", "Martha", "wired the deposit to", "before noon",
     "{a} sent {b} the advance payment electronically before midday.",
     "{b} received the advance payment electronically from {a} before midday."),
    ("dative_transfer", "Chloe", "Sanjay", "forwarded the incident log to", "",
     "{a} passed along the outage record to {b}.",
     "{b} received the outage record passed along by {a}."),
    ("dative_transfer", "Isaac", "Vera", "sold the vintage oscilloscope to", "",
     "{a} transferred the old oscilloscope to {b} in exchange for payment.",
     "{b} bought the old oscilloscope from {a}."),
    ("dative_transfer", "Talia", "Colin", "lent the field recorder to", "",
     "{a} allowed {b} to borrow the portable audio recorder.",
     "{b} borrowed the portable audio recorder from {a}."),
    ("dative_transfer", "Ruben", "Greta", "delivered the signed warrant to", "",
     "{a} brought {b} the authorized warrant in person.",
     "{b} received the authorized warrant in person from {a}."),
    ("dative_transfer", "Simone", "Paul", "emailed the revised tariff sheet to", "",
     "{a} sent {b} the updated fee schedule by email.",
     "{b} was sent the updated fee schedule by email from {a}."),
    ("dative_transfer", "Malik", "Audrey", "assigned the urgent ticket to", "",
     "{a} put {b} in charge of solving the high-priority issue.",
     "{b} was put in charge of solving the high-priority issue by {a}."),
    ("dative_transfer", "Yuki", "Henrik", "shipped the spare turbine blades to", "",
     "{a} dispatched replacement turbine blades to {b}.",
     "{b} was sent replacement turbine blades by {a}."),
    ("dative_transfer", "Diana", "Victor", "paid the consulting fee to", "",
     "{a} compensated {b} for the advisory work.",
     "{b} was compensated by {a} for the advisory work."),
    ("dative_transfer", "Andre", "Rosa", "transferred ownership of the domain to", "",
     "{a} gave legal control of the web domain to {b}.",
     "{b} received legal control of the web domain from {a}."),
    ("dative_transfer", "Mina", "Evan", "returned the borrowed torque wrench to", "",
     "{a} gave {b} back the torque wrench that had been borrowed.",
     "{b} got back the borrowed torque wrench from {a}."),
    ("dative_transfer", "Philip", "Tessa", "donated the reference library to", "",
     "{a} gifted the collection of reference books to {b}.",
     "{b} was gifted the collection of reference books by {a}."),
    ("dative_transfer", "Carmen", "Joel", "reported the sensor anomaly to", "",
     "{a} notified {b} about the irregular reading from the sensor.",
     "{b} was notified by {a} about the irregular reading from the sensor."),
    ("dative_transfer", "Bram", "Fiona", "granted database write access to", "",
     "{a} gave {b} permission to edit records in the database.",
     "{b} was given permission by {a} to edit records in the database."),
    ("dative_transfer", "Selena", "Lloyd", "pitched the packaging redesign to", "",
     "{a} presented the new packaging proposal to {b}.",
     "{b} heard the new packaging proposal presented by {a}."),
    ("dative_transfer", "Owen", "Maya", "delegated the vendor negotiation to", "",
     "{a} handed responsibility for supplier bargaining over to {b}.",
     "{b} was handed responsibility for supplier bargaining by {a}."),
    ("dative_transfer", "Sora", "Lucas", "revealed the encryption passphrase to", "",
     "{a} disclosed the secret decryption phrase to {b}.",
     "{b} was told the secret decryption phrase by {a}."),
    ("dative_transfer", "Hana", "Curtis", "mailed the notarized deed to", "",
     "{a} posted the certified property document to {b}.",
     "{b} was mailed the certified property document by {a}."),
    ("dative_transfer", "Gideon", "Paula", "issued a formal warning to", "",
     "{a} gave {b} an official disciplinary notice.",
     "{b} received an official disciplinary notice from {a}."),

    # --- asymmetric_social (20) ---
    ("asymmetric_social", "Tessa", "Devon", "offered shelter to", "during the blackout",
     "{a} invited {b} to stay safely indoors while the power was out.",
     "{b} was offered a safe place to stay by {a} while the power was out."),
    ("asymmetric_social", "The curator", "the restorer", "blamed", "for the cracked varnish",
     "{a} held {b} responsible for the damage to the varnish.",
     "{b} was held responsible by {a} for the damage to the varnish."),
    ("asymmetric_social", "Nora", "Ivo", "persuaded", "to delay the launch",
     "{a} convinced {b} that the launch should be postponed.",
     "{b} was convinced by {a} that the launch should be postponed."),
    ("asymmetric_social", "The dispatcher", "the pilot", "warned", "about severe crosswinds",
     "{a} alerted {b} that dangerous side winds were blowing.",
     "{b} was alerted by {a} that dangerous side winds were blowing."),
    ("asymmetric_social", "Adrian", "Lucinda", "forgave", "for missing the hearing",
     "{a} pardoned {b} despite the missed hearing.",
     "{b} was pardoned by {a} despite the missed hearing."),
    ("asymmetric_social", "The inspector", "the contractor", "accused", "of falsifying logs",
     "{a} charged {b} with forging the records.",
     "{b} was charged by {a} with forging the records."),
    ("asymmetric_social", "Miriam", "Toby", "protected", "from the hostile buyout",
     "{a} shielded {b} against the aggressive takeover attempt.",
     "{b} was shielded by {a} against the aggressive takeover attempt."),
    ("asymmetric_social", "The pharmacist", "the patient", "advised", "to stop the dosage",
     "{a} recommended that {b} discontinue the medicine.",
     "{b} was told by {a} to discontinue the medicine."),
    ("asymmetric_social", "Helena", "Vincent", "owed three months of rent to", "",
     "{a} still had to pay {b} for three unpaid months of rent.",
     "{b} was still owed three unpaid months of rent by {a}."),
    ("asymmetric_social", "The reporter", "the minister", "questioned", "about the leaked memo",
     "{a} pressed {b} for answers regarding the disclosed memo.",
     "{b} was pressed for answers by {a} regarding the disclosed memo."),
    ("asymmetric_social", "Caleb", "Beatrice", "thanked", "for fixing the brake line",
     "{a} expressed gratitude to {b} for repairing the brake line.",
     "{b} received gratitude from {a} for repairing the brake line."),
    ("asymmetric_social", "The referee", "the striker", "penalized", "for the late tackle",
     "{a} called a foul on {b} over the overdue tackle.",
     "{b} had a foul called by {a} over the overdue tackle."),
    ("asymmetric_social", "Laila", "Marcus", "promised to cover the shift for", "",
     "{a} gave {b} a firm commitment to work the shift.",
     "{b} received a firm commitment from {a} to work the shift."),
    ("asymmetric_social", "The auditor", "the treasurer", "pressed", "for the bank statements",
     "{a} demanded that {b} hand over the banking records.",
     "{b} was pressed to hand over the banking records by {a}."),
    ("asymmetric_social", "Simon", "Claire", "defended", "during the committee hearing",
     "{a} spoke up in support of {b} in front of the committee.",
     "{b} was supported publicly by {a} in front of the committee."),
    ("asymmetric_social", "The landlord", "the tenant", "evicted", "after the lease expired",
     "{a} forced {b} to leave once the rental agreement ended.",
     "{b} was forced to leave by {a} once the rental agreement ended."),
    ("asymmetric_social", "Evelyn", "Rowan", "begged", "not to sell the workshop",
     "{a} pleaded with {b} to keep the workshop instead of selling it.",
     "{b} was pleaded with by {a} to keep the workshop instead of selling it."),
    ("asymmetric_social", "The mediator", "the union", "reassured", "about the pension fund",
     "{a} calmed the worries of {b} regarding the retirement fund.",
     "{b} had worries calmed by {a} regarding the retirement fund."),
    ("asymmetric_social", "Kendra", "Nathan", "trusted", "with the master ledger",
     "{a} relied on {b} to guard the main account book.",
     "{b} was relied on by {a} to guard the main account book."),
    ("asymmetric_social", "The captain", "the engineer", "ordered", "to shut the main valve",
     "{a} commanded {b} to close the primary valve.",
     "{b} was commanded by {a} to close the primary valve."),
]

def capitalize_first(s):
    return s[0].upper() + s[1:] if s else s

def lower_the(s):
    return "t" + s[1:] if s.startswith("The ") else s

def build_roles():
    out = []
    for sub, x, y, verb, tail, p_act, p_pas in ROLES_SPECS:
        # Handle capitalization cleanly when "The ..." swaps into object position
        x_subj, y_subj = capitalize_first(x), capitalize_first(y)
        x_obj, y_obj = lower_the(x), lower_the(y)
        c1 = f"{x_subj} {verb} {y_obj} {tail}." if tail else f"{x_subj} {verb} {y_obj}."
        c2 = f"{y_subj} {verb} {x_obj} {tail}." if tail else f"{y_subj} {verb} {x_obj}."
        q1_cong = capitalize_first(p_act.format(a=x_subj, b=y_obj))
        q1_incong = capitalize_first(p_pas.format(a=x_obj, b=y_subj))
        q2_cong = capitalize_first(p_act.format(a=y_subj, b=x_obj))
        q2_incong = capitalize_first(p_pas.format(a=y_obj, b=x_subj))
        out.append((sub, c1, c2, q1_cong, q1_incong, q2_cong, q2_incong))
    return out


# ---------------------------------------------------------------------------
# 2. ORDER (70 items): 35 temporal_before_after + 35 causal_chain
# ---------------------------------------------------------------------------
# Temporal: (clause_a, clause_b, para_a, para_b)
# C1 = "{A} before {b}." ; C2 = "{B} before {a}." (EXACT same word multiset!)
# Q1_cong:   "First {para_a}, and afterward {para_b}." (A then B)
# Q1_incong: "Prior to {para_b}, {para_a}."           (B then A — wait: uses clause form!)
# Cleanest natural English without awkward gerunds:
# Q1_cong:   "First {para_a}, and then {para_b}."
# Q1_incong: "Only after {para_a} did it happen that..." -> NO, that mentions A first!
# To mention B first while STILL meaning "A happened before B":
#   "Before {para_b}, {para_a}."  -> mentions B first, means A happened before B!
#   Wait: let's avoid the literal word "before" in the paraphrase so queries are genuine paraphrases!
#   Use "Ahead of the moment when {para_b}, {para_a}." OR "Earlier than when {para_b}, {para_a}."
#   Even cleaner: "{para_b_cap} occurred only after {para_a}." -> MENTIONS B FIRST, MEANS A BEFORE B, ZERO "before" OVERLAP!
#   CHECK THAT!
#     "The pressure fell only after the crew shut the hatch."
#     - Mentions pressure (B) FIRST, crew/hatch (A) SECOND! (surface order matches C2!)
#     - Meaning: crew shut the hatch FIRST, pressure fell SECOND! (semantic match = C1!)
#   AND for Q1_cong:
#     "First the crew shut the hatch, and afterward the pressure fell."
#     - Mentions crew/hatch (A) FIRST, pressure (B) SECOND! (surface order matches C1!)
#     - Meaning: crew shut the hatch FIRST, pressure fell SECOND! (semantic match = C1!)
#   THAT IS SO CLEAN AND NATURAL!!

TEMPORAL_SPECS = [
    ("the crew sealed the hatch", "the pressure dropped",
     "the crew shut the hatch", "the pressure fell"),
    ("the auditor signed the report", "the board convened",
     "the auditor endorsed the document", "the board met"),
    ("the cache expired", "the client retried the request",
     "the cached entry timed out", "the client sent a repeat request"),
    ("the nurse sterilized the tray", "the surgeon arrived",
     "the nurse disinfected the tray", "the surgeon showed up"),
    ("the ferry departed", "the storm reached the harbor",
     "the boat left port", "the storm hit the bay"),
    ("the witness recanted", "the jury reached a verdict",
     "the witness withdrew the testimony", "the jury made its ruling"),
    ("the backup finished", "the power grid failed",
     "data copying completed", "the electrical grid went down"),
    ("the chef plated the soup", "the guests sat down",
     "the cook ladled out the soup", "the diners took their seats"),
    ("the merger closed", "the regulator issued the fine",
     "the corporate deal was finalized", "the agency imposed the penalty"),
    ("the technician cut the power", "the panel opened",
     "the technician shut off electricity", "the panel was opened"),
    ("the alarm sounded", "the smoke reached the hallway",
     "the warning bell rang", "smoke entered the corridor"),
    ("the editor revised the headline", "the paper printed",
     "the editor altered the headline", "the presses ran"),
    ("the train braked", "the barrier lowered",
     "the locomotive slowed down", "the crossing gate came down"),
    ("the tenant moved out", "the roof leaked",
     "the renter vacated the apartment", "water came through the roof"),
    ("the founder resigned", "the shares plunged",
     "the company creator stepped down", "the stock price tumbled"),
    ("the paint dried", "the movers carried the sofa inside",
     "the wall coating hardened", "the movers brought the couch indoors"),
    ("the battery drained", "the drone returned to base",
     "the power cell ran empty", "the aircraft made it back to base"),
    ("the clerk locked the vault", "the courier arrived",
     "the clerk secured the safe", "the messenger got there"),
    ("the bridge reopened", "the holiday traffic began",
     "the crossing became open again", "holiday travelers started driving"),
    ("the patent expired", "the rival released its clone",
     "the legal patent lapsed", "the competitor launched its copy"),
    ("the gardener pruned the orchard", "the frost arrived",
     "the gardener trimmed the trees", "freezing weather set in"),
    ("the server rebooted", "the patch took effect",
     "the machine restarted", "the software fix became active"),
    ("the choir rehearsed", "the conductor changed the tempo",
     "the singers practiced", "the director altered the pace"),
    ("the invoice cleared", "the supplier shipped the steel",
     "the payment went through", "the vendor dispatched the steel"),
    ("the diver surfaced", "the oxygen gauge hit red",
     "the swimmer rose to the top", "the air meter reached critical"),
    ("the committee adjourned", "the minority filed its dissent",
     "the panel ended its session", "the dissenting members submitted their note"),
    ("the vaccine thawed", "the clinic opened its doors",
     "the doses warmed up", "the clinic let patients inside"),
    ("the dam spilled over", "the valley evacuated",
     "water overflowed the dam", "residents left the valley"),
    ("the script terminated", "the log file flushed",
     "the program exited", "the buffered log entries wrote to disk"),
    ("the buyer inspected the hull", "the deed transferred",
     "the purchaser checked the vessel body", "the title changed hands"),
    ("the referee blew the whistle", "the ball crossed the line",
     "the official halted play", "the ball passed over the goal line"),
    ("the kiln cooled", "the potter unloaded the bowls",
     "the furnace lost its heat", "the potter took out the bowls"),
    ("the analyst flagged the anomaly", "the trade settled",
     "the analyst marked the odd transaction", "the trade finalized settlement"),
    ("the curtain fell", "the orchestra finished the coda",
     "the stage drape dropped", "the musicians completed the closing passage"),
    ("the landlord changed the locks", "the court issued an order",
     "the owner installed new locks", "the judge handed down a ruling"),
]

# Causal: (np_a, np_b, verb, para_a, para_b)
# C1 = "{A} {verb} {b}." ; C2 = "{B} {verb} {a}." (EXACT same word multiset!)
# Q1_cong:   "{para_a} brought about {para_b}." (A then B)
# Q1_incong: "{para_b} resulted from {para_a}."  (B then A, same meaning C1!)
CAUSAL_SPECS = [
    ("the firmware update", "the router outage", "caused",
     "installing the new firmware", "the router going offline"),
    ("the port strike", "the timber shortage", "caused",
     "the dockworker stoppage", "the scarcity of lumber"),
    ("the memory leak", "the worker crash", "triggered",
     "unfreed memory buildup", "the background worker failing"),
    ("the long drought", "the reservoir drop", "caused",
     "prolonged dry weather", "falling water levels in the basin"),
    ("the schema change", "the nightly failure", "triggered",
     "altering the table layout", "the overnight job breaking"),
    ("the rate hike", "the lending slowdown", "caused",
     "raising interest rates", "slower mortgage borrowing"),
    ("the loose gasket", "the coolant leak", "caused",
     "the unfastened seal", "coolant escaping the engine"),
    ("the DNS error", "the login outage", "triggered",
     "broken domain name records", "users being unable to sign in"),
    ("the heavy snowfall", "the flight delays", "caused",
     "thick falling snow", "planes departing late"),
    ("the tariff hike", "the price surge", "triggered",
     "higher import duties", "rising retail prices"),
    ("the power surge", "the motor damage", "caused",
     "a sudden voltage spike", "harm to the compressor motor"),
    ("the missing index", "the query slowdown", "caused",
     "lacking a database index", "sluggish lookup speed"),
    ("the volcanic ash", "the fleet grounding", "triggered",
     "airborne eruption ash", "aircraft being kept on the ground"),
    ("the recall notice", "the stock selloff", "triggered",
     "announcing the safety recall", "investors dumping shares"),
    ("the clogged filter", "the airflow drop", "caused",
     "blocked filter mesh", "weaker air movement"),
    ("the expired certificate", "the webhook failure", "triggered",
     "a lapsed TLS credential", "outgoing webhooks getting blocked"),
    ("the coastal erosion", "the seawall collapse", "caused",
     "wearing away of the shore", "failure of the seawall base"),
    ("the hiring freeze", "the triage backlog", "caused",
     "halting new recruitment", "longer intake wait lines"),
    ("the clock skew", "the token rejection", "triggered",
     "drifting system clocks", "authentication tokens failing validation"),
    ("the rail derailment", "the coal shortage", "caused",
     "the train leaving the tracks", "interrupted coal deliveries"),
    ("the salt spray", "the railing corrosion", "caused",
     "ocean mist on the deck", "rusting of the metal rails"),
    ("the retry storm", "the gateway overload", "triggered",
     "a flood of repeated client attempts", "the billing service getting overwhelmed"),
    ("the oil spill", "the fishery closure", "caused",
     "crude oil leaking into the bay", "shutting down shellfish harvesting"),
    ("the broken thermostat", "the greenhouse freeze", "caused",
     "a failed temperature controller", "plants freezing inside the glasshouse"),
    ("the zoning reform", "the housing boom", "triggered",
     "revising land-use rules", "a wave of apartment building"),
    ("the fiber cut", "the phone blackout", "caused",
     "severing the optical cable", "loss of telephone service"),
    ("the fungal blight", "the harvest loss", "caused",
     "the spreading plant fungus", "destruction of the coffee crop"),
    ("the bad checkpoint", "the training abort", "triggered",
     "a corrupted saved state", "the model training job stopping"),
    ("the subsidy cut", "the solar slump", "caused",
     "reducing government rebates", "fewer rooftop solar installations"),
    ("the bearing wear", "the spindle vibration", "caused",
     "worn-out shaft bearings", "shaking of the rotating spindle"),
    ("the rapid thaw", "the hillside mudslide", "triggered",
     "sudden snowmelt", "mud sliding down the slope"),
    ("the queue pileup", "the alert delay", "caused",
     "a backlog of pending messages", "late delivery of fraud warnings"),
    ("the voltage drop", "the light dimming", "caused",
     "weaker electrical supply", "the theater lamps growing faint"),
    ("the defective batch", "the paint peeling", "caused",
     "a flawed manufacturing lot", "coatings flaking off the walls"),
    ("the budget shortfall", "the bridge delay", "caused",
     "insufficient public funds", "postponing the bridge upgrade"),
]


def build_order():
    out = []
    for a, b, pa, pb in TEMPORAL_SPECS:
        c1 = f"{capitalize_first(a)} before {b}."
        c2 = f"{capitalize_first(b)} before {a}."
        q1_cong = f"First {pa}, and afterward {pb}."
        q1_incong = f"{capitalize_first(pb)} only after {pa}."
        q2_cong = f"First {pb}, and afterward {pa}."
        q2_incong = f"{capitalize_first(pa)} only after {pb}."
        out.append(("temporal_before_after", c1, c2, q1_cong, q1_incong, q2_cong, q2_incong))
    for a, b, verb, pa, pb in CAUSAL_SPECS:
        c1 = f"{capitalize_first(a)} {verb} {b}."
        c2 = f"{capitalize_first(b)} {verb} {a}."
        q1_cong = f"{capitalize_first(pa)} brought about {pb}."
        q1_incong = f"{capitalize_first(pb)} resulted from {pa}."
        q2_cong = f"{capitalize_first(pb)} brought about {pa}."
        q2_incong = f"{capitalize_first(pa)} resulted from {pb}."
        out.append(("causal_chain", c1, c2, q1_cong, q1_incong, q2_cong, q2_incong))
    return out


# ---------------------------------------------------------------------------
# 3. CONDITION (70 items): 35 if_then_converse + 35 only_if_converse
# ---------------------------------------------------------------------------
# If-then:
#   C1 = "If {p}, {q}."
#   C2 = "If {q}, {p}."  (EXACT same word multiset!)
#   Q1_cong:   "Whenever {pp}, {pq}." (mentions P then Q; means C1)
#   Q1_incong: "{pq_cap} whenever {pp}." (mentions Q then P; means C1!)
#   Q2_cong:   "Whenever {pq}, {pp}." (mentions Q then P; means C2)
#   Q2_incong: "{pp_cap} whenever {pq}." (mentions P then Q; means C2!)
IF_THEN_SPECS = [
    ("the server overheats", "the scheduler pauses new jobs",
     "the server gets too hot", "the scheduler holds back incoming jobs"),
    ("the client misses two payments", "the lender freezes the credit line",
     "the borrower skips two installments", "the lender suspends the credit account"),
    ("the wind exceeds fifty knots", "the crane crew halts lifts",
     "gusts blow past fifty knots", "the crane team stops hoisting"),
    ("the build fails a unit test", "the pipeline blocks deployment",
     "a unit test fails in the build", "the release pipeline stops the rollout"),
    ("the patient develops a rash", "the clinic stops the antibiotic",
     "a skin rash appears on the patient", "the clinic halts the antibiotic course"),
    ("the river passes flood stage", "the county closes the low bridge",
     "river water rises above flood level", "county officials shut the low crossing"),
    ("the signature expires", "the gateway rejects the packet",
     "the cryptographic signature lapses", "the gateway refuses the message"),
    ("the tenant sublets the apartment", "the landlord cancels the lease",
     "the renter leases the unit to someone else", "the owner terminates the rental contract"),
    ("the sensor reads zero oxygen", "the chamber vents automatically",
     "oxygen drops to zero on the meter", "the chamber opens its vents by itself"),
    ("the supplier ships late", "the contract deducts five percent",
     "the vendor delivers behind schedule", "the agreement cuts five percent off the price"),
    ("the battery drops below ten percent", "the tablet dims the screen",
     "charge falls under ten percent", "the device lowers display brightness"),
    ("the quorum falls short", "the council postpones the vote",
     "too few members attend", "the council defers balloting"),
    ("the firewall detects a port scan", "the system bans the address",
     "port-scanning traffic is spotted", "the security system blocks that IP"),
    ("the freezer loses power", "the pharmacy discards the insulin",
     "electricity goes out in the freezer", "the pharmacy throws out the insulin"),
    ("the ticket goes unanswered for four hours", "the desk escalates the case",
     "four hours pass with no reply to the ticket", "support staff escalate the request"),
    ("the auditor finds a hidden conflict", "the firm voids the bid",
     "an undisclosed conflict is uncovered", "the company invalidates the proposal"),
    ("the humidity rises above eighty percent", "the archive seals the vault",
     "moisture climbs past eighty percent", "archivists shut the storage vault tight"),
    ("the primary replica lags by ten seconds", "the router shifts reads",
     "the main replica falls ten seconds behind", "the router redirects read traffic"),
    ("the frost hits before harvest", "the insurer pays the claim",
     "freezing weather strikes ahead of picking", "the insurance company compensates the grower"),
    ("the driver exceeds the hour limit", "the dispatcher locks the truck",
     "driving hours pass the legal cap", "dispatch immobilizes the vehicle"),
    ("the witness refuses to testify", "the prosecutor drops the charge",
     "the witness declines to take the stand", "the state dismisses the count"),
    ("the voltage spikes", "the breaker trips immediately",
     "electrical voltage jumps sharply", "the circuit breaker cuts off at once"),
    ("the sample shows lead", "the city issues a boil notice",
     "lead turns up in water testing", "municipal officials tell residents to boil water"),
    ("the student plagiarizes a draft", "the dean revokes the fellowship",
     "uncredited text is copied in a draft", "the dean cancels the grant"),
    ("the disk fills past ninety percent", "the daemon purges old logs",
     "storage usage crosses ninety percent", "the background service deletes aged logs"),
    ("the buyer cancels within seven days", "the shop refunds the fee",
     "the customer calls off the purchase inside a week", "the store returns the payment"),
    ("the alarm stays silent for thirty minutes", "the guard logs all clear",
     "half an hour passes with no alert", "the officer records an all-clear entry"),
    ("the soil acidity drops too low", "the grower spreads lime",
     "earth becomes overly acidic", "the farmer applies agricultural lime"),
    ("the candidate declines the offer", "the team calls the runner-up",
     "the applicant turns down the job offer", "hiring staff contact the second choice"),
    ("the anchor drags in the current", "the crew starts the engine",
     "the anchor loses its grip in the flow", "sailors fire up the propulsion motor"),
    ("the filing lacks prior art", "the examiner rejects the patent",
     "prior-art references are missing from the application", "the patent office turns down the filing"),
    ("the pressure valve sticks", "the boiler shuts down",
     "the relief valve jams shut", "the heating unit powers off"),
    ("the parcel misses customs clearance", "the carrier returns the box",
     "the shipment fails border inspection", "the courier sends the package back"),
    ("the model invents a citation", "the verifier flags the answer",
     "a fabricated reference appears in the output", "the automated checker marks the response"),
    ("the bridge toll doubles", "commuters switch to rail",
     "the crossing fee rises twofold", "daily travelers move onto trains"),
]

# Only-if:
#   C1 = "{Q} only if {p}."   (means: Q requires P, i.e. Q -> P)
#   C2 = "{P} only if {q}."   (EXACT same word multiset! means: P requires Q, i.e. P -> Q)
#   Q1_cong:   "{pq_cap} requires that {pp}."   (mentions Q then P; means C1!)
#   Q1_incong: "Without {pp_np}, {pq_neg}." -> even cleaner, keep parallel clause structure:
#              "It is mandatory that {pp} in order for {pq_inf}."
#   Wait — let's make sure DeBERTa-v3 NLI sees mutual entailment cleanly on BOTH frames!
#   Compare:
#     C1: "The vault opens only if two officers enter their keys."
#     Q1_cong:   "The vault cannot open unless two officers enter their keys." -> wait, "cannot open unless" IS exact English equivalence of "opens only if"!
#     Let's check:
#       Q1_cong (Q then P):   "The vault cannot unlock without two officers submitting their keys."  (OR "For the vault to unlock, two officers must submit their keys." -> Q then P!)
#       Q1_incong (P then Q): "Two officers must submit their keys for the vault to unlock."          (P then Q!)
#     WHOA!! CHECK THOSE TWO SENTENCES!!
#       1. "For the vault to unlock, two officers must submit their keys."
#          - Mentions vault/unlock (Q) FIRST, officers/keys (P) SECOND! (congruent with C1!)
#          - Exact logical meaning: Q -> P (same as C1: "The vault opens only if two officers enter their keys.")!
#       2. "Two officers must submit their keys for the vault to unlock."
#          - Mentions officers/keys (P) FIRST, vault/unlock (Q) SECOND! (incongruent with C1, matches C2's surface order!)
#          - Exact logical meaning: Q -> P (same as C1!)
#     AND for C2 ("Two officers enter their keys only if the vault opens."):
#       3. Q2_cong (P then Q):   "For two officers to submit their keys, the vault must unlock."
#       4. Q2_incong (Q then P): "The vault must unlock for two officers to submit their keys."
#     EVERY SINGLE ONE IS CRYSTAL-CLEAR, NATURAL, UNAMBIGUOUS ENGLISH!!

ONLY_IF_SPECS = [
    ("the vault opens", "two officers enter their keys",
     "the vault to unlock", "the vault must unlock",
     "two officers to submit their keys", "two officers must submit their keys"),
    ("the patch ships", "the test suite passes",
     "the fix to release", "the fix must release",
     "the test suite to succeed", "the test suite must succeed"),
    ("the grant renews", "the lab publishes raw data",
     "funding to continue", "funding must continue",
     "the laboratory to release raw datasets", "the laboratory must release raw datasets"),
    ("the furnace ignites", "the sensor confirms airflow",
     "the burner to light", "the burner must light",
     "the sensor to verify air movement", "the sensor must verify air movement"),
    ("the flight boards", "the cabin crew finishes inspection",
     "passengers to board the plane", "passengers must board the plane",
     "attendants to complete the safety check", "attendants must complete the safety check"),
    ("the refund processes", "the depot scans the return",
     "money to be paid back", "money must be paid back",
     "warehouse staff to log the returned item", "warehouse staff must log the returned item"),
    ("the drone launches", "GPS locks four satellites",
     "the aircraft to take off", "the aircraft must take off",
     "the GPS unit to acquire four satellites", "the GPS unit must acquire four satellites"),
    ("the bank approves the loan", "the borrower posts collateral",
     "the bank to authorize the loan", "the bank must authorize the loan",
     "the borrower to pledge security", "the borrower must pledge security"),
    ("the turbine spins up", "oil pressure reaches normal",
     "the turbine to accelerate", "the turbine must accelerate",
     "lubrication pressure to hit normal", "lubrication pressure must hit normal"),
    ("the invoice pays out", "the director signs the voucher",
     "the bill to be disbursed", "the bill must be disbursed",
     "the director to endorse the voucher", "the director must endorse the voucher"),
    ("the clinic admits walk-ins", "an exam room is free",
     "the clinic to accept unscheduled visitors", "the clinic must accept unscheduled visitors",
     "a treatment room to be available", "a treatment room must be available"),
    ("the script writes live", "the dry run succeeds",
     "the script to modify production", "the script must modify production",
     "the simulated run to pass", "the simulated run must pass"),
    ("the ferry sails", "visibility exceeds half a mile",
     "the boat to depart", "the boat must depart",
     "sightlines to clear half a mile", "sightlines must clear half a mile"),
    ("the warranty holds", "certified parts are installed",
     "coverage to remain valid", "coverage must remain valid",
     "approved components to be fitted", "approved components must be fitted"),
    ("the badge unlocks the cleanroom", "safety training is current",
     "the badge to open the cleanroom", "the badge must open the cleanroom",
     "safety certification to be up to date", "safety certification must be up to date"),
    ("the merger proceeds", "shareholders ratify the terms",
     "the corporate combination to go ahead", "the corporate combination must go ahead",
     "investors to approve the agreement", "investors must approve the agreement"),
    ("the pump starts", "the sump holds water",
     "the pump to begin running", "the pump must begin running",
     "water to be inside the sump basin", "water must be inside the sump basin"),
    ("the court seals the file", "both sides show good cause",
     "the judge to close the record", "the judge must close the record",
     "both parties to present strong grounds", "both parties must present strong grounds"),
    ("the offer stands", "the buyer wires earnest money",
     "the deal to stay valid", "the deal must stay valid",
     "the purchaser to transfer a deposit", "the purchaser must transfer a deposit"),
    ("the oven unlocks", "the chamber cools below ninety",
     "the oven latch to release", "the oven latch must release",
     "internal heat to fall under ninety", "internal heat must fall under ninety"),
    ("the courier releases the parcel", "the recipient shows photo ID",
     "the driver to hand over the package", "the driver must hand over the package",
     "the addressee to present picture identification", "the addressee must present picture identification"),
    ("the cluster promotes a standby", "three nodes agree",
     "a replica to become primary", "a replica must become primary",
     "three servers to reach consensus", "three servers must reach consensus"),
    ("the union ratifies the deal", "overtime rates rise",
     "workers to approve the agreement", "workers must approve the agreement",
     "extra-hour pay to increase", "extra-hour pay must increase"),
    ("the museum lends the painting", "the gallery insures transit",
     "the museum to loan the artwork", "the museum must loan the artwork",
     "the borrowing gallery to cover shipping insurance", "the borrowing gallery must cover shipping insurance"),
    ("the laser fires", "the interlock switch closes",
     "the beam to emit", "the beam must emit",
     "the safety interlock to shut", "the safety interlock must shut"),
    ("the account upgrades", "the card clears verification",
     "the higher tier to activate", "the higher tier must activate",
     "the payment card to pass validation", "the payment card must pass validation"),
    ("the dam opens its gates", "inflow tops capacity",
     "the spillway gates to open", "the spillway gates must open",
     "incoming water to exceed storage limits", "incoming water must exceed storage limits"),
    ("the permit extends", "the site passes noise testing",
     "the license to renew", "the license must renew",
     "the premises to clear sound inspection", "the premises must clear sound inspection"),
    ("the train departs track four", "the east switch aligns",
     "the train to leave platform four", "the train must leave platform four",
     "the eastern switch to lock in alignment", "the eastern switch must lock in alignment"),
    ("the pharmacy fills the refill", "the doctor renews the script",
     "the pharmacist to dispense another bottle", "the pharmacist must dispense another bottle",
     "the physician to authorize a fresh prescription", "the physician must authorize a fresh prescription"),
    ("the backup restores", "the checksum matches the manifest",
     "recovery to proceed", "recovery must proceed",
     "the verified hash to agree with the manifest", "the verified hash must agree with the manifest"),
    ("the district cancels classes", "county buses stop running",
     "schools to close for the day", "schools must close for the day",
     "county bus service to halt", "county bus service must halt"),
    ("the engine restarts", "the fuel line bleeds clear",
     "the motor to run again", "the motor must run again",
     "air to purge from the fuel line", "air must purge from the fuel line"),
    ("the paper prints the correction", "the source confirms the date",
     "the editor to publish the erratum", "the editor must publish the erratum",
     "the original source to verify the date", "the original source must verify the date"),
    ("the crane lowers the beam", "the riggers clear the zone",
     "the crane to set down the steel beam", "the crane must set down the steel beam",
     "every rigger to step outside the drop area", "every rigger must step outside the drop area"),
]


def build_condition():
    out = []
    for p, q, pp, pq in IF_THEN_SPECS:
        c1 = f"If {p}, {q}."
        c2 = f"If {q}, {p}."
        q1_cong = f"Whenever {pp}, {pq}."
        q1_incong = f"{capitalize_first(pq)} whenever {pp}."
        q2_cong = f"Whenever {pq}, {pp}."
        q2_incong = f"{capitalize_first(pp)} whenever {pq}."
        out.append(("if_then_converse", c1, c2, q1_cong, q1_incong, q2_cong, q2_incong))
    for q, p, q_to, q_must, p_to, p_must in ONLY_IF_SPECS:
        c1 = f"{capitalize_first(q)} only if {p}."
        c2 = f"{capitalize_first(p)} only if {q}."
        q1_cong = f"For {q_to}, {p_must}."
        q1_incong = f"{capitalize_first(p_must)} for {q_to}."
        q2_cong = f"For {p_to}, {q_must}."
        q2_incong = f"{capitalize_first(q_must)} for {p_to}."
        out.append(("only_if_converse", c1, c2, q1_cong, q1_incong, q2_cong, q2_incong))
    return out


def word_list(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def main():
    items = []
    for cat, prefix, rows in [
        ("roles", "ROLE", build_roles()),
        ("order", "ORDER", build_order()),
        ("condition", "COND", build_condition()),
    ]:
        assert len(rows) == 70, (cat, len(rows))
        for idx, (sub, c1, c2, q1c, q1i, q2c, q2i) in enumerate(rows, 1):
            w1, w2 = Counter(word_list(c1)), Counter(word_list(c2))
            assert w1 == w2, f"Word multiset mismatch in {prefix}_{idx:03d}: {w1 - w2} vs {w2 - w1}\n  {c1}\n  {c2}"
            assert c1 != c2
            items.append({
                "id": f"{prefix}_{idx:03d}",
                "category": cat,
                "subcategory": sub,
                "c1": c1,
                "c2": c2,
                "comparisons": [
                    {"comp_id": f"{prefix}_{idx:03d}_Q1C", "query": q1c, "right": "c1", "wrong": "c2", "surface_order": "congruent"},
                    {"comp_id": f"{prefix}_{idx:03d}_Q1I", "query": q1i, "right": "c1", "wrong": "c2", "surface_order": "incongruent"},
                    {"comp_id": f"{prefix}_{idx:03d}_Q2C", "query": q2c, "right": "c2", "wrong": "c1", "surface_order": "congruent"},
                    {"comp_id": f"{prefix}_{idx:03d}_Q2I", "query": q2i, "right": "c2", "wrong": "c1", "surface_order": "incongruent"},
                ],
            })

    assert len(items) == 210
    total_comps = sum(len(x["comparisons"]) for x in items)
    assert total_comps == 840
    # Verify unique C1s
    assert len({x["c1"] for x in items}) == 210

    payload = {
        "schema": "rag-relational-benchmark-840-v1",
        "language": "en",
        "n_items": len(items),
        "n_comparisons": total_comps,
        "counts_by_category": {
            c: {"items": sum(1 for x in items if x["category"] == c),
                "comparisons": sum(len(x["comparisons"]) for x in items if x["category"] == c)}
            for c in ("roles", "order", "condition")
        },
        "design_invariants": {
            "exact_same_word_multiset_c1_c2": True,
            "unigram_overlap_baseline_tie_split": 0.5,
            "surface_position_baseline": 0.5,
        },
        "items": items,
    }
    raw = json.dumps(payload, ensure_ascii=False, indent=1)
    OUT.write_text(raw)
    sha = hashlib.sha256(raw.encode()).hexdigest()
    print(f"Wrote {OUT}: {len(items)} items, {total_comps} comparisons, sha256={sha}")


if __name__ == "__main__":
    main()
