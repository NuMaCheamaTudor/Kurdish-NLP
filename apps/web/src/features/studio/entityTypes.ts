/** What the less obvious entity types cover, judged from the training data. */
const MEANINGS: Record<string, string> = {
  ATTACK: "killing or injury",
  COMPETITION: "league or cup",
  EQUIPMENT: "equipment",
  GEO: "country, region or city",
  LOC: "place",
  MILITARY: "police, army or soldiers",
  MISC: "other name",
  ORG: "organization or team",
  PER: "person",
  THANKS: "thanks or praise",
};

export const entityMeaning = (label: string): string | undefined => MEANINGS[label];
