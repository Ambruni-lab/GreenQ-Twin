"""
GreenQ-Twin: grid-aware EV charging scheduler (baseline).

Chooses the lowest-carbon hours before a departure deadline to deliver the
energy a fleet vehicle needs, and compares emissions with charging immediately.

Usage:
  python charging_scheduler.py                # uses a built-in synthetic 24h profile
  python charging_scheduler.py --csv grid.csv # csv columns: hour,gco2_per_kwh
"""
import argparse
import csv
import math

# Synthetic daily carbon-intensity profile (gCO2/kWh), low at night/midday solar,
# high in the evening peak. Replace with real grid data when available.
SYNTHETIC_PROFILE = [
    620, 600, 590, 585, 590, 610, 640, 600, 540, 470, 420, 390,
    380, 385, 410, 460, 540, 630, 700, 720, 690, 650, 640, 630,
]


def load_profile(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [float(r["gco2_per_kwh"]) for r in rows]


def charge_now(carbon, start_hour, hours_needed):
    return [(start_hour + i) % len(carbon) for i in range(hours_needed)]


def greenest_hours(carbon, start_hour, hours_needed, deadline_hour):
    """Pick the lowest-carbon hours in [start_hour, deadline_hour)."""
    window = [(start_hour + i) % len(carbon) for i in range(deadline_hour - start_hour)]
    if len(window) < hours_needed:
        raise ValueError("deadline too early to deliver the required energy")
    return sorted(window, key=lambda h: carbon[h])[:hours_needed]


def emissions(carbon, hours, kwh_per_hour):
    return sum(carbon[h] * kwh_per_hour for h in hours) / 1000.0  # kgCO2e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=None)
    p.add_argument("--energy_kwh", type=float, default=30.0, help="energy needed")
    p.add_argument("--charger_kw", type=float, default=7.4, help="charger power")
    p.add_argument("--start", type=int, default=18, help="plug-in hour (0-23)")
    p.add_argument("--deadline", type=int, default=30, help="departure hour (can exceed 24)")
    args = p.parse_args()

    carbon = load_profile(args.csv) if args.csv else SYNTHETIC_PROFILE
    kwh_per_hour = args.charger_kw
    hours_needed = math.ceil(args.energy_kwh / kwh_per_hour)

    # Charge-now baseline: start immediately at plug-in
    now = charge_now(carbon, args.start, hours_needed)
    # Carbon-aware: restrict to the time before departure
    smart = greenest_hours(carbon, args.start, hours_needed, args.deadline)

    e_now = emissions(carbon, now, kwh_per_hour)
    e_smart = emissions(carbon, smart, kwh_per_hour)
    print(f"Hours of charging needed: {hours_needed}")
    print(f"Charge-now hours:   {sorted(now)}  -> {e_now:.2f} kgCO2e")
    print(f"Carbon-aware hours: {sorted(smart)} -> {e_smart:.2f} kgCO2e")
    if e_now > 0:
        print(f"Reduction: {100 * (e_now - e_smart) / e_now:.1f}%")


if __name__ == "__main__":
    main()
