"""Labelled sample corpus: short guides about city cycling and transit.

This is sample data for demos and for the retrieval evaluation in
``app/evaluation.py`` — clearly labelled ``source="seed"`` so it can be
filtered out or deleted. Loading is idempotent thanks to content-hash
dedupe in the ingestion service.
"""

from __future__ import annotations

from app.services import IngestionService

SEED_DOCUMENTS: list[dict] = [
    {
        "title": "Bicycle Maintenance Basics",
        "tags": ["bicycle", "maintenance"],
        "body": "Regular bicycle maintenance keeps every ride safe. Check the "
                "chain for wear, lubricate it weekly, and inspect the brakes "
                "before each trip. Worn brake pads and a stretched chain are "
                "the most common causes of poor shifting and weak stopping. "
                "A five minute check of tires, brakes, and chain prevents "
                "most roadside breakdowns.",
    },
    {
        "title": "Fixing a Flat Tire",
        "tags": ["bicycle", "repair"],
        "body": "A flat tire usually means a puncture in the inner tube. "
                "Remove the wheel, lever one side of the tire off the rim, "
                "and pull the tube out. Inflate the tube slightly to find "
                "the leak, roughen the area, apply glue, and press on a "
                "patch. Reinstall the tube, seat the tire, and inflate to "
                "the pressure printed on the sidewall with a pump.",
    },
    {
        "title": "Winter Cycling Safety",
        "tags": ["bicycle", "winter", "safety"],
        "body": "Winter cycling demands preparation for snow and ice. Studded "
                "tires grip icy roads, while wider tires float over fresh "
                "snow. Dress in layers, keep hands and feet warm, and use "
                "bright lights because winter days are short. Brake early "
                "and gently on ice, and avoid painted road markings, which "
                "become slippery when wet or frozen.",
    },
    {
        "title": "Choosing a Helmet",
        "tags": ["bicycle", "safety"],
        "body": "A helmet only protects you if it fits correctly. The helmet "
                "should sit level on your head, low on the forehead, and "
                "the straps should form a V under each ear. Look for a "
                "recognized safety standard sticker inside the shell. "
                "Replace any helmet after a crash, even if the damage is "
                "not visible, because the foam compresses on impact.",
    },
    {
        "title": "Bus Fares and Passes",
        "tags": ["transit", "fares"],
        "body": "A single bus ticket includes one transfer within ninety "
                "minutes. Monthly passes give unlimited rides on buses and "
                "trains and are cheaper for daily commuters than paying "
                "each fare. Students and seniors qualify for discounted "
                "passes. Keep your ticket until the end of the trip, "
                "because inspectors may ask for proof of payment.",
    },
    {
        "title": "Train Station Guide",
        "tags": ["transit", "train"],
        "body": "Train stations list departures on platform displays. Arrive "
                "a few minutes early, check the platform number, and stand "
                "behind the yellow line until the train stops. Tickets can "
                "be bought at machines near the entrance or with a transit "
                "card. Bicycles are allowed on trains outside rush hour, "
                "in the marked cars at the end of the platform.",
    },
    {
        "title": "Secure Bicycle Parking",
        "tags": ["bicycle", "parking"],
        "body": "Secure parking prevents bicycle theft. Lock the frame and "
                "one wheel to a fixed rack with a hardened U-lock, never "
                "just the front wheel. Choose busy, well lit racks or "
                "indoor storage rooms with controlled access. Register "
                "your bicycle serial number so police can return it if it "
                "is stolen and recovered.",
    },
    {
        "title": "Cycling Routes and Maps",
        "tags": ["bicycle", "routes"],
        "body": "Good cycling routes favour quiet streets and separated "
                "paths over fast roads. River paths and rail trails give "
                "flat, car free riding across the city. A route map shows "
                "path surfaces, water fountains, and repair stands. Plan "
                "your route before leaving, and prefer streets with bike "
                "lanes when a path is not available.",
    },
    {
        "title": "Accessibility on Public Transit",
        "tags": ["transit", "accessibility"],
        "body": "Accessible transit serves everyone. Low floor buses deploy "
                "a ramp for wheelchair users and people with strollers. "
                "Priority seating near the front is reserved for seniors "
                "and riders with disabilities. Stations provide elevators, "
                "tactile paving, and audio announcements so blind riders "
                "can navigate independently.",
    },
    {
        "title": "Electric Bikes Explained",
        "tags": ["bicycle", "electric"],
        "body": "An electric bike adds a motor and battery to a normal "
                "bicycle frame. Most motors assist up to 25 kilometres per "
                "hour and stop when you stop pedalling. Battery range "
                "depends on hills, rider weight, and assist level, "
                "typically 40 to 100 kilometres per charge. Charge the "
                "battery indoors and store it away from extreme cold.",
    },
    {
        "title": "Riding in Traffic",
        "tags": ["bicycle", "safety", "traffic"],
        "body": "Riding in traffic is safest when you are predictable. Ride "
                "in a straight line, signal every turn with your arm, and "
                "take the lane at intersections so drivers see you. Watch "
                "for opening car doors and turning trucks. Make eye "
                "contact with drivers before crossing in front of them, "
                "and never pass a turning vehicle on its blind side.",
    },
    {
        "title": "Transit Trip Planning",
        "tags": ["transit", "planning"],
        "body": "Planning a transit trip starts with the schedule. Trip "
                "planner apps combine bus and train times, walking "
                "segments, and transfer points into one route. Check "
                "arrival times before leaving, because weekend service "
                "runs less often. A good plan leaves a few minutes of "
                "buffer at each transfer in case the first bus is late.",
    },
    {
        "title": "Bicycle Locks Compared",
        "tags": ["bicycle", "parking", "locks"],
        "body": "Bicycle locks differ in strength and weight. A hardened "
                "U-lock resists bolt cutters and is the standard choice "
                "for city parking. Cable locks are light but can be cut "
                "in seconds, so they only suit quick stops. Heavy chain "
                "locks protect expensive bicycles left overnight. Two "
                "different locks force a thief to carry two tools.",
    },
    {
        "title": "Night Riding Visibility",
        "tags": ["bicycle", "safety", "night"],
        "body": "At night, visibility is safety. Use a white front light "
                "and a red rear light, both bright enough to be seen from "
                "a block away. Reflective clothing and ankle bands catch "
                "headlights and show drivers your pedalling motion. "
                "Darkness hides potholes and debris, so slow down and "
                "choose lit streets over unlit paths after dark.",
    },
    {
        "title": "Folding Bikes for Commuters",
        "tags": ["bicycle", "commuter"],
        "body": "A folding bike suits commuters who combine cycling with "
                "transit. The frame folds in under a minute, so the bike "
                "can ride the train or bus at rush hour and store under a "
                "desk at work. Small wheels accelerate quickly but feel "
                "harsher on rough roads. Commuters value the flexibility "
                "more than top speed.",
    },
    {
        "title": "Community Bike Workshops",
        "tags": ["bicycle", "repair", "community"],
        "body": "Community bike workshops teach repair skills with shared "
                "tools. Volunteers help visitors fix brakes, true wheels, "
                "and replace chains in evening classes. The workshops "
                "recycle donated bicycles and sell them cheaply to new "
                "riders. Learning basic maintenance at a workshop makes "
                "every later repair faster and cheaper.",
    },
]


def load_seed(ingestion: IngestionService) -> tuple[int, int]:
    """Load the seed corpus. Returns (created, duplicates)."""
    created = duplicates = 0
    for doc in SEED_DOCUMENTS:
        _, is_duplicate = ingestion.ingest(
            title=doc["title"], body=doc["body"], source="seed",
            tags=list(doc["tags"]), metadata={"sample": True},
        )
        if is_duplicate:
            duplicates += 1
        else:
            created += 1
    return created, duplicates
