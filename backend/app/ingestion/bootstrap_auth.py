import os
from pprint import pprint

from app.ingestion.yahoo_client import YahooFantasyClient


def main() -> None:
    league_key = os.environ["YAHOO_LEAGUE_KEY"]
    client = YahooFantasyClient(league_key=league_key)

    print("\n--- League Settings ---")
    pprint(client.get_league_settings())

    print("\n--- Current Week Matchups ---")
    pprint(client.fetch_weekly_matchups())

    rosters = client.fetch_all_rosters()
    print(f"\nLoaded {len(rosters)} team rosters successfully.")
    for team in rosters:
        print(f"  - {team.team_name} ({len(team.players)} players)")


if __name__ == "__main__":
    main()
