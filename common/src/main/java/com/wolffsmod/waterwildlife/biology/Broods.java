package com.wolffsmod.waterwildlife.biology;

import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/**
 * Where each species spawns and how old it is by then. The places are from FishBase and the sources named here; "tm" is
 * FishBase's age at first maturity.
 */
public final class Broods
{
    private static final Map<String, Breeding> BROODS = all();

    private Broods()
    {}

    /**
     * @param species
     *            its id, such as "european_perch"
     */
    public static Breeding of(String species)
    {
        Breeding breeding = BROODS.get(species);
        if (breeding == null)
            throw new IllegalArgumentException("Nothing is written down about how " + species + " breeds");
        return breeding;
    }

    static Set<String> species()
    {
        return BROODS.keySet();
    }

    private static void published(Map<String, Breeding> broods, String species, SpawningPlace place, double maturity)
    {
        broods.put(species, new Breeding(place, maturity, true, true));
    }

    /** Its place is known, its age only from related species or from its size. */
    private static void estimated(Map<String, Breeding> broods, String species, SpawningPlace place, double maturity)
    {
        broods.put(species, new Breeding(place, maturity, true, false));
    }

    /** Nobody has published either. */
    private static void guessed(Map<String, Breeding> broods, String species, SpawningPlace place, double maturity)
    {
        broods.put(species, new Breeding(place, maturity, false, false));
    }

    private static Map<String, Breeding> all()
    {
        Map<String, Breeding> broods = new HashMap<>();
        // Estimate: FishBase resilience under 15 months; Substrate spawner; flat stones; both guard.
        estimated(broods, "african_jewelfish", SpawningPlace.ROCK, 1.0);
        // FishBase tm=2; Spawns on flooded vegetated plains.
        published(broods, "african_sharptooth_catfish", SpawningPlace.PLANTS, 2.0);
        // Gerber et al. 2009; Wikipedia; Okavango age; eggs among submerged vegetation.
        published(broods, "african_tigerfish", SpawningPlace.PLANTS, 4.0);
        // Estimate from Cyprinus carpio, Brown et al. 2005; No Amur carp age found; mid-Murray carp 1.1-2.7.
        estimated(broods, "amur_carp", SpawningPlace.PLANTS, 2.0);
        // FishBase tm 4-5; Male guards nest dug in sand.
        published(broods, "arapaima", SpawningPlace.BOTTOM, 4.5);
        // FishBase tm 2-5; Gravel and rock; Baltic stocks use seaweed.
        published(broods, "atlantic_herring", SpawningPlace.BOTTOM, 3.5);
        // FishBase maturity 2-3.
        published(broods, "atlantic_mackerel", SpawningPlace.OPEN_WATER, 2.5);
        // FishBase tm 6-7; Internal fertilisation; male guards egg clump.
        published(broods, "atlantic_wolffish", SpawningPlace.ROCK, 6.5);
        // Wikipedia: females first breed at about 22; Animal Diversity Web says 20; eggs among dense water plants.
        published(broods, "australian_lungfish", SpawningPlace.PLANTS, 22.0);
        // FishBase tm=1; Pebbles and sand; mostly dies after spawning.
        published(broods, "ayu", SpawningPlace.BOTTOM, 1.0);
        // FAO: males mature at 3-4, before they change sex; FishBase: spawns freely in river mouths.
        published(broods, "barramundi", SpawningPlace.OPEN_WATER, 3.5);
        // Estimate: related chaetodontids near full size at 2 years; Pairs.
        estimated(broods, "bluecheek_butterflyfish", SpawningPlace.OPEN_WATER, 2.0);
        // Animal Diversity Web: 2 on average, 1-3; redds in gravel.
        published(broods, "brook_trout", SpawningPlace.BOTTOM, 2.0);
        // FishBase maturity rows 1.5-3.5; Redd in gravel.
        published(broods, "brown_trout", SpawningPlace.BOTTOM, 3.0);
        // DeMartini et al. 2018, small species 1-2 years; Diandric protogynous.
        published(broods, "bullethead_parrotfish", SpawningPlace.OPEN_WATER, 1.5);
        // FishBase maturity 4-5; Becomes male around 8 years.
        published(broods, "california_sheephead", SpawningPlace.OPEN_WATER, 4.0);
        // FishBase maturity rows; Missouri, Iowa agencies; Cavity nester: logs, banks, ledges.
        published(broods, "channel_catfish", SpawningPlace.ROCK, 4.0);
        // FishBase tm 1-2; FAO mandarinfish sheet; Semi-buoyant eggs drift in current.
        published(broods, "chinese_perch", SpawningPlace.OPEN_WATER, 1.5);
        // Estimate from FishBase Lm and 6-year lifespan.
        estimated(broods, "common_bluestripe_snapper", SpawningPlace.OPEN_WATER, 2.0);
        // FishBase tm 3-5; Sticky eggs.
        published(broods, "common_bream", SpawningPlace.PLANTS, 4.0);
        // Environment Agency, review of the close season: after 4 years of growth; eggs on gravel.
        published(broods, "common_dace", SpawningPlace.BOTTOM, 4.0);
        // Japanese study, females 7-11 months; Den; female dies after brooding.
        published(broods, "common_octopus", SpawningPlace.ROCK, 0.75);
        // FishBase tm 2-3, maturity rows; Plants or gravel.
        published(broods, "common_roach", SpawningPlace.PLANTS, 3.0);
        // FishBase tm=3-4; on roots and submerged plants.
        published(broods, "common_rudd", SpawningPlace.PLANTS, 3.0);
        // FishBase maturity male 4, female 6; Live-bearer; releases larvae into water.
        published(broods, "copper_rockfish", SpawningPlace.OPEN_WATER, 5.0);
        // Estimate: FishBase resilience; Reunion groupers 1.7-6.7.
        estimated(broods, "coral_hind", SpawningPlace.OPEN_WATER, 4.0);
        // FishBase tm=2; Male digs dish nest and guards.
        published(broods, "cuckoo_wrasse", SpawningPlace.BOTTOM, 2.0);
        // Saipan otolith study (CSIRO MF20049); Matures within first year.
        published(broods, "dash_and_dot_goatfish", SpawningPlace.OPEN_WATER, 1.0);
        // FishBase females 5 years; Male after about 10-12 years.
        published(broods, "dusky_grouper", SpawningPlace.OPEN_WATER, 5.0);
        // Estimate, only a school's page gives an age, 3-5; nest of gravel and pebbles.
        estimated(broods, "eel_tailed_catfish", SpawningPlace.BOTTOM, 4.0);
        // Estimate: FishBase resilience 1.4-4.4 years; Spawning site unknown; placement is a guess.
        guessed(broods, "elephantnose_fish", SpawningPlace.PLANTS, 2.0);
        // Estimate: FishBase resilience 4.5-14 years; Protogyny not confirmed for this species.
        estimated(broods, "emperor_angelfish", SpawningPlace.OPEN_WATER, 4.0);
        // FishBase tm=3-7, very different between rivers; over gravel.
        published(broods, "european_chub", SpawningPlace.BOTTOM, 4.0);
        // FishBase tm 2-4, male rows 1-2; Egg ribbons over submerged objects.
        published(broods, "european_perch", SpawningPlace.PLANTS, 2.0);
        // FishBase maturity male 2.5, female 4.5.
        published(broods, "european_plaice", SpawningPlace.OPEN_WATER, 3.5);
        // FishBase Mediterranean 2-4, maturity rows.
        published(broods, "european_seabass", SpawningPlace.OPEN_WATER, 3.5);
        // Wikipedia, 6-12 months; Eggs on plant leaves; both guard.
        published(broods, "freshwater_angelfish", SpawningPlace.PLANTS, 0.75);
        // FishBase tm=2; Eggs cling to objects by threads.
        published(broods, "garfish", SpawningPlace.PLANTS, 2.0);
        // FishBase tm 5; the male tends a nest of algae on rock.
        published(broods, "garibaldi", SpawningPlace.ROCK, 5.0);
        // FishBase maturity male 1.75, female 2.75; Gravel and stones.
        published(broods, "golden_mahseer", SpawningPlace.BOTTOM, 2.25);
        // North Central CMA: females at about 4; FishBase: floating eggs.
        published(broods, "golden_perch", SpawningPlace.OPEN_WATER, 4.0);
        // FishBase tm=2.
        published(broods, "golden_shiner", SpawningPlace.PLANTS, 2.0);
        // FishBase maturity 2-3.
        published(broods, "gudgeon", SpawningPlace.BOTTOM, 2.5);
        // FishBase maturity rows.
        published(broods, "haddock", SpawningPlace.OPEN_WATER, 3.0);
        // Estimate: FishBase resilience; flathead relatives; No species data; pelagic eggs assumed.
        guessed(broods, "indian_ocean_crocodilefish", SpawningPlace.OPEN_WATER, 2.0);
        // Estimate: FishBase resilience; Thalassoma genus protogynous.
        estimated(broods, "klunzingers_wrasse", SpawningPlace.OPEN_WATER, 1.0);
        // Estimate, no age published for wild ones; FishBase: on pebbles and stones.
        estimated(broods, "lake_char", SpawningPlace.BOTTOM, 4.0);
        // FishBase: spawns at the surface over deep water; first at 2-3.
        published(broods, "lake_constance_whitefish", SpawningPlace.OPEN_WATER, 2.5);
        // Estimate across US agency range, 1-5 years; Male builds gravel nest; latitude matters.
        estimated(broods, "largemouth_bass", SpawningPlace.BOTTOM, 2.0);
        // FishBase tm 1-3; Eggs stick to sand.
        published(broods, "lesser_sand_eel", SpawningPlace.BOTTOM, 2.0);
        // FishBase maturity male 2, female 4; Crevices; male guards.
        published(broods, "lingcod", SpawningPlace.ROCK, 3.0);
        // FishBase tm 3-6.
        published(broods, "longnose_gar", SpawningPlace.PLANTS, 4.5);
        // FishBase tm 3-5; male guards eggs on stony bottom.
        published(broods, "lumpfish", SpawningPlace.ROCK, 4.0);
        // Dulcic & Kraljevic 1994 via DEB entry; male guards rock nest.
        published(broods, "mediterranean_damselfish", SpawningPlace.ROCK, 2.0);
        // FishBase tm 7.1.
        published(broods, "mediterranean_moray", SpawningPlace.OPEN_WATER, 7.1);
        // FishBase tm 1.
        published(broods, "mediterranean_rainbow_wrasse", SpawningPlace.OPEN_WATER, 1.0);
        // Estimate, no data; as similar-sized surgeonfish.
        guessed(broods, "moorish_idol", SpawningPlace.OPEN_WATER, 2.0);
        // Queensland WetlandInfo: about 4; eggs on snags, rocks and in hollow logs.
        published(broods, "murray_cod", SpawningPlace.ROCK, 4.0);
        // ANGFA: in the year after hatching; eggs stick to fine leaves and floating roots.
        published(broods, "murray_river_rainbowfish", SpawningPlace.PLANTS, 1.0);
        // Chapman 1998, 5-6 months.
        published(broods, "neon_tetra", SpawningPlace.PLANTS, 0.5);
        // FishBase tm 2-3.
        published(broods, "nile_perch", SpawningPlace.OPEN_WATER, 2.5);
        // FishBase tm 1-2; maternal mouthbrooder.
        published(broods, "nile_tilapia", SpawningPlace.BOTTOM, 1.5);
        // FishBase tm 2-3.
        published(broods, "northern_pike", SpawningPlace.PLANTS, 2.5);
        // SRAC fact sheet, 9-15 months.
        published(broods, "ocellaris_clownfish", SpawningPlace.ROCK, 1.0);
        // Estimate from Plectorhinchus gaterinus growth; no age published.
        estimated(broods, "oriental_sweetlips", SpawningPlace.OPEN_WATER, 3.0);
        // Estimate from Coris julis, FishBase tm 1.
        estimated(broods, "ornate_wrasse", SpawningPlace.OPEN_WATER, 1.5);
        // Alos et al., first or second year.
        published(broods, "painted_comber", SpawningPlace.OPEN_WATER, 1.5);
        // FishBase maturity rows, female 3, male 2.
        published(broods, "pollack", SpawningPlace.OPEN_WATER, 2.5);
        // Idaho population study, within one year.
        published(broods, "pond_loach", SpawningPlace.PLANTS, 1.0);
        // Estimate from Paracanthurus hepatus; larger species.
        estimated(broods, "powder_blue_tang", SpawningPlace.OPEN_WATER, 1.5);
        // FishBase tm 2; male guards pit nest.
        published(broods, "pumpkinseed", SpawningPlace.BOTTOM, 2.0);
        // FishBase: males 2, females 3.
        published(broods, "rainbow_trout", SpawningPlace.BOTTOM, 2.5);
        // FishBase tm 1; eggs on trailing tree roots.
        published(broods, "red_bellied_piranha", SpawningPlace.PLANTS, 1.0);
        // Morris 2009, about 1 year.
        published(broods, "red_lionfish", SpawningPlace.OPEN_WATER, 1.0);
        // Estimate from Scorpaena porcus 2-3 and length data.
        guessed(broods, "red_scorpionfish", SpawningPlace.OPEN_WATER, 3.0);
        // Estimate from Amphiprion ocellaris.
        estimated(broods, "red_sea_clownfish", SpawningPlace.ROCK, 1.5);
        // Estimate, no age published for Rhinecanthus; demersal nest.
        estimated(broods, "red_sea_picasso_triggerfish", SpawningPlace.BOTTOM, 2.0);
        // Estimate from large maturity size 78 cm (Freitas & Montag 2019); spawns in rising floods.
        guessed(broods, "redtail_catfish", SpawningPlace.OPEN_WATER, 5.0);
        // Published 9-12 months.
        published(broods, "regal_blue_tang", SpawningPlace.OPEN_WATER, 1.0);
        // Pennsylvania Sea Grant: females at 2; IUCN GISD: gravel, sand and clay, but also plants and wood.
        published(broods, "ruffe", SpawningPlace.BOTTOM, 2.0);
        // FishBase tm 2-4; mainly gonochoric, some protogynous.
        published(broods, "saddled_seabream", SpawningPlace.OPEN_WATER, 3.0);
        // FishBase tm 2; sex change about 3.75 years.
        published(broods, "salema", SpawningPlace.OPEN_WATER, 2.0);
        // Estimate from FishBase generation time 1.8 years.
        estimated(broods, "sea_goldie", SpawningPlace.OPEN_WATER, 1.0);
        // FishBase tm 9; egg cases on algae; other records 3-5 years.
        published(broods, "small_spotted_catshark", SpawningPlace.PLANTS, 9.0);
        // Estimate, no data; larger surgeonfish.
        estimated(broods, "sohal_surgeonfish", SpawningPlace.OPEN_WATER, 3.0);
        // FishBase tm 2.
        published(broods, "striped_red_mullet", SpawningPlace.OPEN_WATER, 2.0);
        // Estimate from related anthiines; no age published; protogyny unconfirmed per FishBase.
        estimated(broods, "swallowtail_seaperch", SpawningPlace.OPEN_WATER, 2.0);
        // Estimate between 2 years in captivity and up to 10 reported for wild ones.
        estimated(broods, "tambaqui", SpawningPlace.OPEN_WATER, 5.0);
        // FishBase: males 2-3, females 3-7.
        published(broods, "tench", SpawningPlace.PLANTS, 3.8);
        // FishBase: under stones, guarded by the male; first at 1 year.
        published(broods, "topmouth_gudgeon", SpawningPlace.ROCK, 1.0);
        // FishBase tm 2; potentially hermaphroditic.
        published(broods, "two_banded_seabream", SpawningPlace.OPEN_WATER, 2.0);
        // FishBase maturity: male 2.5, female 3.5; male guards plant/root nest.
        published(broods, "wels_catfish", SpawningPlace.PLANTS, 3.0);
        // FishBase tm 2-5, mostly 2-3.5.
        published(broods, "yellowfin_tuna", SpawningPlace.OPEN_WATER, 2.5);
        // Estimate from Sphyraena relatives; no age published.
        estimated(broods, "yellowmouth_barracuda", SpawningPlace.OPEN_WATER, 3.0);
        // FishBase, 3-10 usually 4; male guards pit nest.
        published(broods, "zander", SpawningPlace.BOTTOM, 4.0);
        // Lab staging study, about 3 months; scatters over gravel, often near plants.
        published(broods, "zebrafish", SpawningPlace.BOTTOM, 0.25);
        // Pardee et al. 2021, Hawaii: males 2.8, females 4.4; FishBase: on seaward reefs and offshore banks.
        published(broods, "giant_trevally", SpawningPlace.OPEN_WATER, 3.6);
        // FishBase tm 5-7, Great Barrier Reef; spawns in groups of tens to more than a hundred.
        published(broods, "humphead_wrasse", SpawningPlace.OPEN_WATER, 6.0);
        // Estimate from its size; Florida Museum: males push the female to the surface, the eggs float.
        estimated(broods, "longspine_porcupinefish", SpawningPlace.OPEN_WATER, 1.5);
        // FishBase: 4-5 months, eggs and larvae drift in the open sea.
        published(broods, "mahi_mahi", SpawningPlace.OPEN_WATER, 0.4);
        // Estimate from its size; Reef Builders, spawning in an aquarium: floating eggs.
        estimated(broods, "ribbon_eel", SpawningPlace.OPEN_WATER, 3.0);
        // Estimate from its size; California Academy of Sciences: from burrow to burrow, the eggs drift away.
        estimated(broods, "spotted_garden_eel", SpawningPlace.OPEN_WATER, 2.0);
        // Bears live young, so there is no place of eggs to tell: they hide among plants. FishBase: males mature at 2 months, females at 3.
        guessed(broods, "guppy", SpawningPlace.PLANTS, 0.21);
        // FishBase: the female fixes her eggs to plants or rocks. Its age is an estimate from a population that doubles in 1.4 to 4.4 years.
        estimated(broods, "bronze_corydoras", SpawningPlace.PLANTS, 1.00);
        // FishBase names no place; cichlids like it lay on wood, stones and leaves. Crampton 2008: its western relative is mature within a year.
        guessed(broods, "blue_discus", SpawningPlace.ROCK, 1.00);
        // FishBase: under a nest of bubbles that the male guards, for which there is no word here; it floats among plants. Mature in less than a year.
        guessed(broods, "siamese_fighting_fish", SpawningPlace.PLANTS, 0.50);
        // Seriously Fish: scatters its eggs freely and does not guard them; barbs like it do so over plants. FishBase: mature in less than a year.
        guessed(broods, "tiger_barb", SpawningPlace.PLANTS, 0.50);
        // FishBase: on the underside of broad leaves. Its age is an estimate from a population that doubles in less than 15 months.
        estimated(broods, "harlequin_rasbora", SpawningPlace.PLANTS, 0.75);
        // Seriously Fish: migrates upriver, the eggs drift into flooded banks; mature at 12 to 15 cm. Its age is an estimate from that.
        estimated(broods, "clown_loach", SpawningPlace.OPEN_WATER, 3.00);
        // FishBase: in a floating nest of bubbles, for which there is no word here; it is woven with plants. Its age is an estimate.
        guessed(broods, "dwarf_gourami", SpawningPlace.PLANTS, 1.00);
        // FishBase: sticky eggs on submerged plants; tm=1.
        published(broods, "goldfish", SpawningPlace.PLANTS, 1.00);
        // FishBase: first spawning at 7-9; eggs float up into the platelet ice below the sea ice.
        published(broods, "antarctic_silverfish", SpawningPlace.OPEN_WATER, 8.00);
        // Ross Sea: females spawn from 16.6 years, males from 12.8; eggs found floating below the ice.
        published(broods, "antarctic_toothfish", SpawningPlace.OPEN_WATER, 15.00);
        // FishBase: first spawning at 6-8; Detrich et al. 2005: males guard eggs in shallow hollows.
        published(broods, "blackfin_icefish", SpawningPlace.BOTTOM, 7.00);
        // Eggs are laid into sponges. Its age is given as 5 years and as 7 to 21.
        estimated(broods, "emerald_rockcod", SpawningPlace.ROCK, 6.00);
        // Siberian Arctic: mature at 2-3; spawns below the ice, the eggs float.
        published(broods, "polar_cod", SpawningPlace.OPEN_WATER, 2.50);
        // Nielsen et al. 2016: females mature at about 156 years. It bears live young, so no place is told.
        guessed(broods, "greenland_shark", SpawningPlace.OPEN_WATER, 150.00);
        // Norway: females mature at 2 years, males at 1; eggs in crevices, guarded by the male.
        published(broods, "shorthorn_sculpin", SpawningPlace.ROCK, 2.00);
        // Animal Diversity Web: 1.7 to 7 years; the eggs float.
        published(broods, "atlantic_cod", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase: matures at 18-20 cm; the eggs float. The age is an estimate.
        estimated(broods, "japanese_horse_mackerel", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: matures at 34 cm; the eggs float. The age is an estimate.
        estimated(broods, "red_seabream", SpawningPlace.OPEN_WATER, 4.00);
        // Shiraishi et al. 2011: 2 years at 60-63 cm; the eggs float.
        published(broods, "japanese_amberjack", SpawningPlace.OPEN_WATER, 2.00);
        // Nothing found for the species; its relatives shed floating eggs.
        guessed(broods, "asian_sheepshead_wrasse", SpawningPlace.OPEN_WATER, 5.00);
        // FishBase: the eggs stick to stones at about 20 m, March to May. The age is an estimate.
        estimated(broods, "tiger_pufferfish", SpawningPlace.BOTTOM, 3.00);
        // FishBase: the eggs float. The age is an estimate.
        estimated(broods, "pacific_sardine", SpawningPlace.OPEN_WATER, 2.00);
        // Nothing found.
        guessed(broods, "old_wife", SpawningPlace.OPEN_WATER, 2.00);
        // Fishes of Australia: females mature at 2-4 years; the eggs float.
        published(broods, "eastern_blue_groper", SpawningPlace.OPEN_WATER, 3.00);
        // FishBase: 10 to 16 eggs in spiral cases, wedged into crevices of shallow reefs. The age is an estimate.
        estimated(broods, "port_jackson_shark", SpawningPlace.ROCK, 10.00);
        // Spawns first at about 4 years and 39 cm; the eggs float.
        published(broods, "australian_salmon", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase: eggs and larvae drift in the open sea, mature at 5 cm. Its age is an estimate from that.
        estimated(broods, "spotted_lanternfish", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: it lays eggs, and its larvae drift in the open sea. Its age is an estimate from its size.
        estimated(broods, "sloanes_viperfish", SpawningPlace.OPEN_WATER, 3.00);
        // FishBase: presumably floating rafts of jelly, the larvae drift near the surface. Its age is an estimate.
        estimated(broods, "humpback_anglerfish", SpawningPlace.OPEN_WATER, 4.00);
        // Its larvae drift in the upper water, as those of all eels. Its age is an estimate.
        estimated(broods, "gulper_eel", SpawningPlace.OPEN_WATER, 5.00);
        // It releases eggs and sperm into the water, being both sexes at once. Its age is an estimate.
        estimated(broods, "tripodfish", SpawningPlace.OPEN_WATER, 5.00);
        // Hardly a ripe female was ever caught; grenadiers like it release floating eggs. Its age is an estimate.
        guessed(broods, "abyssal_grenadier", SpawningPlace.OPEN_WATER, 10.00);
        // National Park Service, Katmai: returns at 3-5 years; eggs in nests dug in gravel.
        published(broods, "sockeye_salmon", SpawningPlace.BOTTOM, 4.00);
        // COSEWIC 2012: mature at 5-7 years; eggs in nests dug in gravel.
        published(broods, "bull_trout", SpawningPlace.BOTTOM, 6.00);
        // Females mature at 14-30 years; sticky eggs over gravel and rock.
        published(broods, "white_sturgeon", SpawningPlace.BOTTOM, 20.00);
        // FishBase: matures at 5-7 years; eggs in nests dug in gravel.
        published(broods, "siberian_taimen", SpawningPlace.BOTTOM, 6.00);
        // Alaska Department of Fish and Game: first spawns at 4-6 years, over gravel.
        published(broods, "arctic_grayling", SpawningPlace.BOTTOM, 5.00);
        // FishBase: males mature at 9-15 years, females at 16-20; sticky eggs over gravel.
        published(broods, "siberian_sturgeon", SpawningPlace.BOTTOM, 14.00);
        // Matures at 2-3 years; sticky eggs on plants and gravel.
        published(broods, "redside_shiner", SpawningPlace.PLANTS, 2.50);
        // A mouthbrooder; the age is an estimate after other mbuna.
        estimated(broods, "electric_yellow_cichlid", SpawningPlace.BOTTOM, 1.00);
        // A mouthbrooder; the age is an estimate after other mbuna.
        estimated(broods, "zebra_mbuna", SpawningPlace.BOTTOM, 1.00);
        // A mouthbrooder; nothing found on its age at maturity.
        guessed(broods, "venustus_cichlid", SpawningPlace.BOTTOM, 1.50);
        // A mouthbrooder; keepers report up to 6 years until it matures.
        estimated(broods, "frontosa_cichlid", SpawningPlace.BOTTOM, 5.00);
        // MarLIN: 1-2 years. The female carries her eggs under her body, so that she needs no place of her own for them.
        guessed(broods, "shore_crab", SpawningPlace.BOTTOM, 1.50);
        // FishBase: breeds all year round, without cohorts that tell its age.
        guessed(broods, "veiled_anglemouth", SpawningPlace.OPEN_WATER, 2.00);
        // Matures at about 12 cm, which it reaches at one year; the eggs float.
        published(broods, "peruvian_anchoveta", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: matures at 37 cm; the eggs float. The age is an estimate.
        estimated(broods, "alaska_pollock", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase: matures at 41 cm; the eggs float. The age is an estimate.
        estimated(broods, "skipjack_tuna", SpawningPlace.OPEN_WATER, 1.50);
        // FishBase: mature at 3 to 4 years; spawns at sea, the eggs drift.
        published(broods, "flathead_grey_mullet", SpawningPlace.OPEN_WATER, 3.50);
        // FishBase: matures at 51 cm; the eggs float. The age is an estimate.
        estimated(broods, "largehead_hairtail", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: the male builds a nest of plants on the bottom and guards it. The age is an estimate.
        estimated(broods, "three_spined_stickleback", SpawningPlace.BOTTOM, 1.00);
        // Bears live young, so there is no place of eggs to tell. Females born early in the year mature within 21 to 28 days, late ones the next season.
        guessed(broods, "western_mosquitofish", SpawningPlace.PLANTS, 0.20);
        // FishBase: spawns in the strong current of large rivers, where the eggs drift. The age is an estimate.
        estimated(broods, "grass_carp", SpawningPlace.OPEN_WATER, 5.00);
        // U.S. Fish and Wildlife Service: mature at 3 to 8 years; FishBase: spawns in the upper water of fast rivers.
        published(broods, "silver_carp", SpawningPlace.OPEN_WATER, 5.00);
        // FishBase: spawns in shallow riffles or along stony shores. The age is an estimate.
        estimated(broods, "common_bleak", SpawningPlace.BOTTOM, 2.00);
        // Add-my-Pet: 18 years; Wikipedia: 17 to 33. The females dig their nests on beaches.
        published(broods, "loggerhead_turtle", SpawningPlace.LAND, 18.00);
        // FishBase: mature at 128 cm on average, without an age, so ours is an estimate. It bears one to six live young, so no place is told.
        guessed(broods, "grey_reef_shark", SpawningPlace.OPEN_WATER, 9.00);
        // The mother carries the eggs on her arms until larvae swim off, and they become polyps on hard ground, which is left out here.
        guessed(broods, "moon_jellyfish", SpawningPlace.OPEN_WATER, 0.50);
        // Spawns into open water, without polyps. It lives about nine months; the age at maturity is estimated from that.
        estimated(broods, "mauve_stinger", SpawningPlace.OPEN_WATER, 0.25);
        // Its larvae become polyps on hard ground, which is left out here.
        guessed(broods, "barrel_jellyfish", SpawningPlace.OPEN_WATER, 0.50);
        // It appears from July to November and lives for one summer. Its larvae become polyps on hard ground, which is left out here.
        guessed(broods, "fried_egg_jellyfish", SpawningPlace.OPEN_WATER, 0.40);
        // The mother keeps the eggs until larvae swim off, and they become polyps on hard ground, which is left out here.
        guessed(broods, "compass_jellyfish", SpawningPlace.OPEN_WATER, 0.40);
        // The mother carries the eggs on her arms until larvae swim off, and they become polyps on hard ground, which is left out here.
        guessed(broods, "lions_mane_jellyfish", SpawningPlace.OPEN_WATER, 0.70);
        // It spawns in river mouths at the end of summer. Its larvae become polyps under stones there, which is left out here.
        guessed(broods, "australian_box_jellyfish", SpawningPlace.OPEN_WATER, 0.30);
        // Colonies are of one sex and spawn into open water. The age at maturity is an estimate.
        estimated(broods, "portuguese_man_o_war", SpawningPlace.OPEN_WATER, 0.50);
        // FishBase: males mature in their first or second year, 1 mm eggs that hatch after two days; eggs drift.
        published(broods, "gilthead_seabream", SpawningPlace.OPEN_WATER, 1.50);
        // FishBase: in a nest of seaweed that the male builds; Fishes of the NE Atlantic and Mediterranean: females at 2, males at 2-3.
        published(broods, "east_atlantic_peacock_wrasse", SpawningPlace.PLANTS, 2.00);
        // The father broods the eggs in his mouth, in a cave (FishBase), for which there is no place of its own; the age is a guess from its size.
        guessed(broods, "cardinalfish", SpawningPlace.ROCK, 1.00);
        // FishBase: eggs hang on algae by threads; Fishes of the NE Atlantic and Mediterranean: mature at 1 year.
        published(broods, "big_scale_sand_smelt", SpawningPlace.PLANTS, 1.00);
        // FishBase: sticky threads anchor the eggs in algae; the age is an estimate from its size.
        estimated(broods, "black_faced_blenny", SpawningPlace.PLANTS, 1.00);
        // Fishipedia: eggs drift in open water; Morato and others 2007: half are mature at 1.7 years.
        published(broods, "wide_eyed_flounder", SpawningPlace.OPEN_WATER, 1.70);
        // Mature at about 11 cm or 2.5 years on the coast of Mexico (Marine Biology Research 2022); the male guards eggs on bare rock.
        published(broods, "sergeant_major", SpawningPlace.ROCK, 2.50);
        // Florida Museum: males at about 2 years, females at 4.
        published(broods, "great_barracuda", SpawningPlace.OPEN_WATER, 3.00);
        // Florida Museum: mature at 6-7 years; spawns offshore in summer.
        published(broods, "atlantic_tarpon", SpawningPlace.OPEN_WATER, 6.50);
        // Pairs rise at dusk and shed floating eggs; no age published.
        estimated(broods, "queen_angelfish", SpawningPlace.OPEN_WATER, 3.00);
        // Forms pairs; floating eggs as in other butterflyfish; no age published.
        estimated(broods, "barberfish", SpawningPlace.OPEN_WATER, 1.50);
        // Mature at about 41 cm and 3-5 years in the Gulf of California.
        published(broods, "leopard_grouper", SpawningPlace.OPEN_WATER, 4.00);
        // Males hold courting grounds; no age published.
        estimated(broods, "mexican_hogfish", SpawningPlace.OPEN_WATER, 2.50);
        // Mature at 2-3 years in California, 3-4 in Alaska; sticky eggs on eelgrass and kelp.
        published(broods, "pacific_herring", SpawningPlace.PLANTS, 3.00);
        // Males mature at 7-8 years, females at 8-12.
        published(broods, "pacific_halibut", SpawningPlace.OPEN_WATER, 9.00);
        // The eggs sink to the bottom; the age is an estimate after those bred in laboratories.
        estimated(broods, "blind_cave_tetra", SpawningPlace.BOTTOM, 0.70);
        // The female carries the eggs in her gill chamber for months, which no place here stands for; mature at about 6 years.
        published(broods, "northern_cavefish", SpawningPlace.BOTTOM, 6.00);
        // Sticky eggs that end up in crevices of the bottom; the age is an estimate, as it grows slowly.
        estimated(broods, "congo_blind_barb", SpawningPlace.BOTTOM, 3.00);
        // As the stone loach above ground, which spawns over gravel and stones; nobody has seen it in the caves.
        estimated(broods, "european_cave_loach", SpawningPlace.BOTTOM, 2.00);
        // Nothing found.
        guessed(broods, "horned_golden_line_barbel", SpawningPlace.BOTTOM, 2.00);
        // Nothing found.
        guessed(broods, "pnar_mahseer", SpawningPlace.BOTTOM, 4.00);
        // Wikipedia, FishBase: mature at one year; eggs on flooded plants of the shore.
        published(broods, "common_galaxias", SpawningPlace.PLANTS, 1.00);
        // Negro River: mature at 1-2 years, at about 25 cm; gathers over shallow water plants of the shore to spawn.
        published(broods, "creole_perch", SpawningPlace.PLANTS, 1.50);
        // FishBase and a study of the Pantanal: pits in shallow sand, guarded by the male; no age found.
        estimated(broods, "trahira", SpawningPlace.BOTTOM, 1.50);
        // Wikipedia: females at 4-5 years; migrates upstream and sheds drifting eggs.
        published(broods, "golden_dorado", SpawningPlace.OPEN_WATER, 4.50);
        // FishBase: hundreds of clear eggs, shed freely in the tank; no age found.
        estimated(broods, "bloodfin_tetra", SpawningPlace.PLANTS, 0.80);
        // Tasmania's fisheries service: males at 8-12 years, females at 10-20 and more; spawns once, in the Coral Sea.
        published(broods, "short_finned_eel", SpawningPlace.OPEN_WATER, 14.00);
        // FishBase: eggs attached to water plants and roots, mature at 3-4 cm; no age found.
        estimated(broods, "eastern_rainbowfish", SpawningPlace.PLANTS, 0.80);
        // Males defend a patch of the bottom where females lay single eggs; mature within months, no figure settled.
        estimated(broods, "desert_pupfish", SpawningPlace.BOTTOM, 0.50);
        // Colorado Parks and Wildlife: 5-7 years; gravel bars.
        published(broods, "colorado_pikeminnow", SpawningPlace.BOTTOM, 6.00);
        // US Fish and Wildlife Service: 3-4 years; over gravel and cobble.
        published(broods, "razorback_sucker", SpawningPlace.BOTTOM, 4.00);
        // Nothing found; place as in its smaller relative, the African tigerfish.
        guessed(broods, "goliath_tigerfish", SpawningPlace.PLANTS, 5.00);
        // FishBase: males at 6.4 years, females at 9; gravel beds.
        published(broods, "largemouth_yellowfish", SpawningPlace.BOTTOM, 7.50);
        // Nothing found; place as in its relative, the African sharptooth catfish.
        guessed(broods, "vundu", SpawningPlace.PLANTS, 3.00);
        // Sheds many eggs among plants in shallow water; mature at 6 cm, no age found.
        estimated(broods, "rosy_barb", SpawningPlace.PLANTS, 1.00);
        // Spawning migrations when rivers rise; neither place nor age found.
        guessed(broods, "goonch", SpawningPlace.BOTTOM, 5.00);
        // Wikipedia: mature at 9-12 months; scatters eggs among plants.
        published(broods, "congo_tetra", SpawningPlace.PLANTS, 0.90);
        // FishBase: lays eggs and tends them; neither place nor age found.
        guessed(broods, "upside_down_catfish", SpawningPlace.BOTTOM, 1.50);
        // Wikipedia: mature after one year; eggs on plants.
        published(broods, "chubbyhead_barb", SpawningPlace.PLANTS, 1.00);
        // Bears one calf in the open sea. Mature at 5 to 15 years, females at about 10.
        guessed(broods, "blue_whale", SpawningPlace.OPEN_WATER, 10.00);
        // Bears one calf in the open sea.
        guessed(broods, "sperm_whale", SpawningPlace.OPEN_WATER, 9.00);
        // Bears about 300 living young. Males mature at about 25 years.
        guessed(broods, "whale_shark", SpawningPlace.OPEN_WATER, 25.00);
        // Mature at 450 to 500 cm by FishBase, without an age, so ours is an estimate. It bears live young, so no place is told.
        guessed(broods, "great_white_shark", SpawningPlace.OPEN_WATER, 26.00);
        // Mature at about 300 cm by FishBase, without an age, so ours is an estimate. It bears live young, so no place is told.
        guessed(broods, "tiger_shark", SpawningPlace.OPEN_WATER, 8.00);
        // Mature at about 250 cm by FishBase, without an age, so ours is an estimate. It bears live young, so no place is told.
        guessed(broods, "great_hammerhead", SpawningPlace.OPEN_WATER, 8.00);
        // Mature at about 200 cm by FishBase, without an age, so ours is an estimate. It bears live young, so no place is told.
        guessed(broods, "bull_shark", SpawningPlace.OPEN_WATER, 15.00);
        // Wikipedia: females at 5 to 6 years, males at 4 to 5. It bears live young, so no place is told.
        guessed(broods, "blue_shark", SpawningPlace.OPEN_WATER, 5.50);
        // Zenodo 17978736: mature within five months; Seriously Fish on Aphaniops dispar: eggs in the substrate.
        published(broods, "arabian_killifish", SpawningPlace.BOTTOM, 0.40);
        // Neither found; related barbels spawn over gravel, and its size suggests a late maturity.
        guessed(broods, "mangar", SpawningPlace.BOTTOM, 6.00);
        // Wikipedia: the female carries the eggs and then sheds them on plants; it lives about two years.
        estimated(broods, "medaka", SpawningPlace.PLANTS, 0.40);
        // Seriously Fish: eggs float, both parents guard them; age from related species.
        estimated(broods, "blotched_snakehead", SpawningPlace.OPEN_WATER, 1.50);
        // Bears live young, which hide among plants; Wikipedia: mature in less than a year.
        published(broods, "sailfin_molly", SpawningPlace.PLANTS, 0.80);
        // Texas Parks and Wildlife: about 10 years; spawns in flooded vegetation.
        published(broods, "alligator_gar", SpawningPlace.PLANTS, 10.00);
        // Females at about 3 years, a review of African lungfish; Wikipedia: the male guards a nest pit for eight weeks.
        published(broods, "marbled_lungfish", SpawningPlace.BOTTOM, 3.00);
        // Alaska Department of Fish and Game: around 3 years; spawns on sand and gravel, also on beaches.
        published(broods, "capelin", SpawningPlace.BOTTOM, 3.00);
        // Its eggs lie on the sea bed, unlike those of Atlantic cod; age from its length at maturity.
        estimated(broods, "pacific_cod", SpawningPlace.BOTTOM, 4.50);
        // Not found; lanternfish shed drifting eggs, and small tropical ones live about a year.
        guessed(broods, "skinnycheek_lanternfish", SpawningPlace.OPEN_WATER, 0.50);
        // Australian Museum: mature at 3-4 years.
        published(broods, "common_jack_mackerel", SpawningPlace.OPEN_WATER, 3.50);
        // FishBase: spawns in pairs, eggs drift; mature at 23 cm. The age is an estimate.
        estimated(broods, "french_angelfish", SpawningPlace.OPEN_WATER, 3.00);
        // FishBase: mature at 16 cm, oldest 9 years; eggs drift. The age is an estimate.
        estimated(broods, "stoplight_parrotfish", SpawningPlace.OPEN_WATER, 2.00);
        // Eggs drift, as those of all surgeonfish. The age is an estimate.
        estimated(broods, "atlantic_blue_tang", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: tm 2 years; eggs drift.
        published(broods, "yellowtail_snapper", SpawningPlace.OPEN_WATER, 2.00);
        // NOAA Fisheries: mature at 4 to 5 years; eggs drift.
        published(broods, "nassau_grouper", SpawningPlace.OPEN_WATER, 4.50);
        // The larvae drift (FishBase); nobody has published an age.
        guessed(broods, "green_moray", SpawningPlace.OPEN_WATER, 6.00);
        // Bears three or four live young, which no place to breed says. The age is an estimate.
        guessed(broods, "southern_stingray", SpawningPlace.OPEN_WATER, 5.00);
        // Bears live young, which no place to breed says. Only widths at maturity are published; the age is an estimate.
        guessed(broods, "common_stingray", SpawningPlace.OPEN_WATER, 5.00);
        // Bears live young, which no place to breed says. No age at maturity is known; ours is an estimate.
        guessed(broods, "bluespotted_ribbontail_ray", SpawningPlace.OPEN_WATER, 4.00);
        // Bears live young, which no place to breed says. Animal Diversity Web: 20 months to 7.5 years; ours lies between.
        guessed(broods, "ocellate_river_stingray", SpawningPlace.OPEN_WATER, 4.00);
        // Bears live young, which no place to breed says. Only lengths at maturity were found; the age is an estimate.
        guessed(broods, "blacktip_reef_shark", SpawningPlace.OPEN_WATER, 6.00);
        // Bears live young, which no place to breed says. Florida Museum: males 10-15, females 15-20.
        guessed(broods, "nurse_shark", SpawningPlace.OPEN_WATER, 15.00);
        // Bears live young, which no place to breed says. Natanson et al. 2006: males 8, females 18.
        guessed(broods, "shortfin_mako", SpawningPlace.OPEN_WATER, 13.00);
        // FishBase: in dense submerged plants. The age is an estimate from its size.
        estimated(broods, "crucian_carp", SpawningPlace.PLANTS, 3.00);
        // It lays into living mussels, for which there is no place here, so the guide leaves it to its text; the mussels sit in soft ground. Mature after a year.
        guessed(broods, "european_bitterling", SpawningPlace.BOTTOM, 1.00);
        // FishBase: in dense vegetation. No age found; mature from about 11 cm on.
        estimated(broods, "european_weatherfish", SpawningPlace.PLANTS, 2.00);
        // FishBase: in shallow, fast riffles. Females mature later than males; the age is an estimate.
        estimated(broods, "common_barbel", SpawningPlace.BOTTOM, 4.00);
        // FishBase: over clean gravel; 1.5 years in Lake Konnevesi, 5.5 in the far north.
        published(broods, "eurasian_minnow", SpawningPlace.BOTTOM, 1.50);
        // FishBase: in a rolling ball of fish on the bottom, in winter; in Central Europe males at 2, females at 3.
        published(broods, "burbot", SpawningPlace.BOTTOM, 2.50);
        // FishBase tm 2; floating eggs.
        published(broods, "white_seabream", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase tm 1-2; floating eggs.
        published(broods, "bogue", SpawningPlace.OPEN_WATER, 1.50);
        // FishBase tm 3; floating eggs.
        published(broods, "brown_meagre", SpawningPlace.OPEN_WATER, 3.00);
        // FishBase tm 2-3; floating eggs.
        published(broods, "common_dentex", SpawningPlace.OPEN_WATER, 2.50);
        // FishBase: 4 years; floating eggs.
        published(broods, "john_dory", SpawningPlace.OPEN_WATER, 4.00);
        // Ak and Genc 2013, Black Sea: 1 year; FishBase: floating eggs.
        published(broods, "greater_weever", SpawningPlace.OPEN_WATER, 1.00);
        // Wikipedia: mature at the end of the second year; FishBase: pelagic eggs over the shelf.
        published(broods, "atlantic_menhaden", SpawningPlace.OPEN_WATER, 2.00);
        // VIMS: males 2, females 4-6; spawns in rivers, where the eggs drift.
        published(broods, "striped_bass", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase: serial spawner of open water, mature at 30 cm; the age is an estimate.
        estimated(broods, "bluefish", SpawningPlace.OPEN_WATER, 2.00);
        // VIMS: females in their second year; NOAA: 1-3; the eggs float.
        published(broods, "black_sea_bass", SpawningPlace.OPEN_WATER, 2.00);
        // Massachusetts DMF: 3-4 years; the eggs float.
        published(broods, "tautog", SpawningPlace.OPEN_WATER, 3.50);
        // ICES: 3-5 years in the eastern stock, later in the western one.
        published(broods, "atlantic_bluefin_tuna", SpawningPlace.OPEN_WATER, 4.00);
        // Animal Diversity Web: mature at 3-5 years; the eggs hang from the ceiling of the den.
        published(broods, "giant_pacific_octopus", SpawningPlace.ROCK, 4.00);
        // Washington Department of Fish and Wildlife: 4-7 years; both parents coil around the eggs in their den.
        published(broods, "wolf_eel", SpawningPlace.ROCK, 5.50);
        // Bears live young, 4 to 29 at a time; females mature at about 10 years (central California).
        guessed(broods, "leopard_shark", SpawningPlace.OPEN_WATER, 10.00);
        // Oregon stock assessment 2015: half of the females mature at 29.3 cm, which its growth curve reaches at 2 years; nests on rock and kelp.
        published(broods, "kelp_greenling", SpawningPlace.ROCK, 2.00);
        // Love and others 1996: males 2-4 years, females 2-5; spawns in groups in open water.
        published(broods, "kelp_bass", SpawningPlace.OPEN_WATER, 3.00);
        // FishBase: eggs on the bottom, guarded by the male; the age is that of the Mediterranean damselfish.
        estimated(broods, "blacksmith", SpawningPlace.ROCK, 2.00);
        // FishBase tm=0.5. The male bears the young live, so that the guide must not say that it spawns somewhere.
        guessed(broods, "long_snouted_seahorse", SpawningPlace.OPEN_WATER, 0.50);
        // SeaLifeBase: mature at 14-18 months; black eggs in clusters on plants.
        published(broods, "common_cuttlefish", SpawningPlace.PLANTS, 1.30);
        // FishBase: floating eggs, mature at 10 cm on average. The age is an estimate.
        estimated(broods, "european_anchovy", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: floating eggs, mature at 38 cm on average. The age is an estimate.
        estimated(broods, "atlantic_bonito", SpawningPlace.OPEN_WATER, 1.50);
        // FishBase tm 3-5; floating eggs.
        published(broods, "turbot", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase: sticky eggs on stones and shells, guarded by the male; females first at 2-3 years, males at 3-4.
        published(broods, "round_goby", SpawningPlace.ROCK, 3.00);
        // FishBase tm 10-30. It bears live young, so no place is told.
        guessed(broods, "spiny_dogfish", SpawningPlace.OPEN_WATER, 15.00);
        // Males mature at 12-16 years, females at 16-22; FishBase: on stone or gravel in large rivers.
        published(broods, "beluga_sturgeon", SpawningPlace.BOTTOM, 16.50);
        // FishBase: spawns in the depths of the Sargasso Sea; the age is an estimate.
        estimated(broods, "european_eel", SpawningPlace.OPEN_WATER, 10.00);
        // FishBase: spawns over clean gravel in shallow, moderate current; the age is an estimate.
        estimated(broods, "european_grayling", SpawningPlace.BOTTOM, 3.00);
        // FishBase: spawns in fast water on gravel or plants; the age is an estimate.
        estimated(broods, "asp", SpawningPlace.BOTTOM, 4.00);
        // FishBase: migrates to spawning places, shallow gravel in current; the age is an estimate.
        estimated(broods, "common_nase", SpawningPlace.BOTTOM, 4.00);
        // FishBase: clumps of eggs under large stones, guarded by the male; the age is an estimate.
        estimated(broods, "european_bullhead", SpawningPlace.ROCK, 2.00);
        // FishBase: migrates short distances upstream to spawn; gravel and the age from related salmonids.
        estimated(broods, "huchen", SpawningPlace.BOTTOM, 5.00);
        // FishBase: males guard the eggs in nests on the ground for about 7 days; the age is an estimate.
        estimated(broods, "bluegill", SpawningPlace.BOTTOM, 2.00);
        // FishBase: the male builds a nest on sand, gravel or rock; the age is an estimate.
        estimated(broods, "smallmouth_bass", SpawningPlace.BOTTOM, 4.00);
        // FishBase: spawns mostly over plants, not only there; the age is an estimate.
        estimated(broods, "yellow_perch", SpawningPlace.PLANTS, 3.00);
        // Known to spawn over rock and gravel; place and age are not from FishBase's summary, the age is an estimate.
        estimated(broods, "walleye", SpawningPlace.ROCK, 4.00);
        // FishBase: spawns in spring as the ice melts; weedy shallows as in the pike, the age is an estimate.
        estimated(broods, "muskellunge", SpawningPlace.PLANTS, 4.00);
        // Known to guard a nest among plants; the age is an estimate.
        estimated(broods, "bowfin", SpawningPlace.PLANTS, 3.00);
        // Known to spawn over gravel in the current of spring floods; the age is an estimate.
        estimated(broods, "american_paddlefish", SpawningPlace.BOTTOM, 8.00);
        // FishBase: spawns in streams; gravel as in other trout, the age is an estimate.
        estimated(broods, "cutthroat_trout", SpawningPlace.BOTTOM, 3.00);
        // Nest of foam in quiet water, guarded by the male; no published age.
        guessed(broods, "electric_eel", SpawningPlace.PLANTS, 3.00);
        // FishBase: both clean a flat rock and guard the eggs; the age is an estimate.
        estimated(broods, "oscar", SpawningPlace.ROCK, 1.50);
        // FishBase: the male broods the eggs in his mouth; no published place, the age is an estimate.
        guessed(broods, "silver_arowana", SpawningPlace.OPEN_WATER, 2.50);
        // Nothing published.
        guessed(broods, "payara", SpawningPlace.OPEN_WATER, 3.00);
        // FishBase: eggs fall on the ground or on plants; the age is an estimate.
        estimated(broods, "marbled_hatchetfish", SpawningPlace.PLANTS, 0.80);
        // Nothing published.
        guessed(broods, "banded_archerfish", SpawningPlace.OPEN_WATER, 1.50);
        // FishBase: spawns in small streams with dense plants; the age is an estimate.
        estimated(broods, "giant_snakehead", SpawningPlace.PLANTS, 2.00);
        // FishBase: migrates to spawn, little is known; place and age are estimates.
        guessed(broods, "mekong_giant_catfish", SpawningPlace.BOTTOM, 15.00);
        // FishBase: the male guards a nest of bubbles; among plants, the age is an estimate.
        estimated(broods, "pearl_gourami", SpawningPlace.PLANTS, 0.80);
        // FishBase: spawns in caves, pairs bond; the age is an estimate.
        estimated(broods, "kribensis", SpawningPlace.ROCK, 0.80);
        // FishBase: pairs, eggs in open water; the age is an estimate.
        estimated(broods, "longfin_bannerfish", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: pairs rise together to spawn; the age is an estimate.
        estimated(broods, "mandarinfish", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: groups and pairs spawn in open water; the age is an estimate.
        estimated(broods, "yellow_tang", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: nests on sand and rubble; the age is an estimate.
        estimated(broods, "clown_triggerfish", SpawningPlace.BOTTOM, 2.50);
        // FishBase: pairs, eggs in open water; the age is an estimate.
        estimated(broods, "copperband_butterflyfish", SpawningPlace.OPEN_WATER, 1.00);
        // No published values found.
        guessed(broods, "foxface_rabbitfish", SpawningPlace.OPEN_WATER, 1.50);
        // FishBase: pairs spawn in open water; the age is an estimate.
        estimated(broods, "bluestreak_cleaner_wrasse", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: the male carries eggs and young in his mouth, so there is no spawning place.
        guessed(broods, "banggai_cardinalfish", SpawningPlace.OPEN_WATER, 0.80);
        // FishBase: nests on sand and rubble; the age is an estimate.
        estimated(broods, "blue_green_chromis", SpawningPlace.BOTTOM, 1.00);
        // FishBase: a male spawns with several females in open water; the age is an estimate.
        estimated(broods, "yellow_boxfish", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: eggs drift in open water; the age is an estimate.
        estimated(broods, "chinese_trumpetfish", SpawningPlace.OPEN_WATER, 2.00);
        // No published values found.
        guessed(broods, "giant_moray", SpawningPlace.OPEN_WATER, 6.00);
        // No published values found.
        guessed(broods, "longfin_batfish", SpawningPlace.OPEN_WATER, 2.00);
        // No published values found.
        guessed(broods, "reef_stonefish", SpawningPlace.BOTTOM, 3.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "whitetip_reef_shark", SpawningPlace.OPEN_WATER, 8.00);
        // NOAA: nests on beaches, mature at 25 to 35 years; the youngest age is used.
        estimated(broods, "green_sea_turtle", SpawningPlace.LAND, 25.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "west_indian_ocean_coelacanth", SpawningPlace.OPEN_WATER, 20.00);
        // FishBase: nests on the ground; the age is an estimate.
        estimated(broods, "queen_triggerfish", SpawningPlace.BOTTOM, 2.50);
        // FishBase: eggs in crevices guarded by the male; the age is an estimate.
        estimated(broods, "royal_gramma", SpawningPlace.ROCK, 1.00);
        // FishBase: pairs, eggs in open water; the age is an estimate.
        estimated(broods, "foureye_butterflyfish", SpawningPlace.OPEN_WATER, 1.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "spotted_eagle_ray", SpawningPlace.OPEN_WATER, 5.00);
        // FishBase: a male spawns with his females in open water; the age is an estimate.
        estimated(broods, "hogfish", SpawningPlace.OPEN_WATER, 2.00);
        // No published values found.
        guessed(broods, "french_grunt", SpawningPlace.OPEN_WATER, 1.50);
        // Bears live young, so there is no spawning place.
        guessed(broods, "giant_manta_ray", SpawningPlace.OPEN_WATER, 9.00);
        // FishBase: mature at 5 to 15 years, spawns once in the deep open sea.
        published(broods, "european_conger", SpawningPlace.OPEN_WATER, 5.00);
        // FishBase: builds a nest of algae in a crevice; the age is an estimate.
        estimated(broods, "ballan_wrasse", SpawningPlace.ROCK, 6.00);
        // No published values looked up.
        guessed(broods, "tub_gurnard", SpawningPlace.OPEN_WATER, 3.00);
        // No published values looked up.
        guessed(broods, "monkfish", SpawningPlace.OPEN_WATER, 6.00);
        // FishBase: lays egg capsules on the shallow bottom; the age is an estimate.
        estimated(broods, "thornback_ray", SpawningPlace.BOTTOM, 7.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "basking_shark", SpawningPlace.OPEN_WATER, 16.00);
        // No published values looked up.
        guessed(broods, "whiting", SpawningPlace.OPEN_WATER, 3.00);
        // No published values looked up.
        guessed(broods, "european_hake", SpawningPlace.OPEN_WATER, 4.00);
        // No published values looked up.
        guessed(broods, "greater_amberjack", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase: eggs in a nest on sand; the age is an estimate.
        estimated(broods, "black_seabream", SpawningPlace.BOTTOM, 3.00);
        // No published values looked up.
        guessed(broods, "ocean_sunfish", SpawningPlace.OPEN_WATER, 8.00);
        // FishBase: buries its eggs in the gravel of rivers; the age is an estimate.
        estimated(broods, "atlantic_salmon", SpawningPlace.BOTTOM, 4.00);
        // FishBase: buries its eggs in the gravel of rivers; the age is an estimate.
        estimated(broods, "chinook_salmon", SpawningPlace.BOTTOM, 4.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "black_rockfish", SpawningPlace.OPEN_WATER, 7.00);
        // No published values looked up.
        guessed(broods, "australasian_snapper", SpawningPlace.OPEN_WATER, 4.00);
        // No published values looked up.
        guessed(broods, "mackerel_icefish", SpawningPlace.BOTTOM, 3.00);
        // The female carries the eggs, so there is no spawning place.
        guessed(broods, "edible_crab", SpawningPlace.BOTTOM, 6.00);
        // No published values looked up.
        guessed(broods, "swordfish", SpawningPlace.OPEN_WATER, 5.00);
        // No published values looked up.
        guessed(broods, "indo_pacific_sailfish", SpawningPlace.OPEN_WATER, 3.00);
        // No published values looked up.
        guessed(broods, "atlantic_halibut", SpawningPlace.OPEN_WATER, 10.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "orca", SpawningPlace.OPEN_WATER, 12.00);
        // Lays its eggs under rocks; the age is an estimate.
        estimated(broods, "giant_cuttlefish", SpawningPlace.ROCK, 0.70);
        // No published values looked up.
        guessed(broods, "roosterfish", SpawningPlace.OPEN_WATER, 4.00);
        // Nests on beaches; the age is an estimate.
        estimated(broods, "hawksbill_turtle", SpawningPlace.LAND, 20.00);
        // No published values looked up.
        guessed(broods, "sharpsnout_seabream", SpawningPlace.OPEN_WATER, 2.00);
        // Buries its eggs in the gravel of rivers as all Pacific salmon do; the age is an estimate.
        estimated(broods, "chum_salmon", SpawningPlace.BOTTOM, 4.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "canary_rockfish", SpawningPlace.OPEN_WATER, 8.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "bat_ray", SpawningPlace.OPEN_WATER, 5.00);
        // FishBase: eggs and larvae drift in open water; the age is an estimate.
        published(broods, "cobia", SpawningPlace.OPEN_WATER, 2.00);
        // The female carries the eggs under her tail.
        guessed(broods, "dungeness_crab", SpawningPlace.BOTTOM, 2.00);
        // FishBase: spawns over pebbles and stones; the age is an estimate.
        estimated(broods, "arctic_char", SpawningPlace.ROCK, 6.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "beluga_whale", SpawningPlace.OPEN_WATER, 8.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "narwhal", SpawningPlace.OPEN_WATER, 8.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "humpback_whale", SpawningPlace.OPEN_WATER, 7.00);
        // The male carries the eggs under his tail.
        guessed(broods, "weedy_seadragon", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: males dig nests in sand and mud; the age is an estimate.
        published(broods, "black_crappie", SpawningPlace.BOTTOM, 2.00);
        // FishBase: spawns over rock; the age is an estimate.
        estimated(broods, "lake_sturgeon", SpawningPlace.ROCK, 20.00);
        // No published values looked up.
        guessed(broods, "cardinal_tetra", SpawningPlace.PLANTS, 0.75);
        // No published values looked up.
        guessed(broods, "electric_catfish", SpawningPlace.BOTTOM, 3.00);
        // No published values looked up.
        guessed(broods, "african_butterflyfish", SpawningPlace.OPEN_WATER, 1.00);
        // Bears live young, so there is no spawning place.
        guessed(broods, "giant_freshwater_stingray", SpawningPlace.OPEN_WATER, 8.00);
        // FishBase: spawns in flooded rivers; the age is an estimate.
        estimated(broods, "rohu", SpawningPlace.OPEN_WATER, 2.50);
        // FishBase: spawns once, in the sea; the age is an estimate.
        estimated(broods, "japanese_eel", SpawningPlace.OPEN_WATER, 8.00);
        // The eggs are kept in the mouth.
        guessed(broods, "spotted_saratoga", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase: spawns when the monsoon raises the rivers; place and age are estimates.
        estimated(broods, "sooty_grunter", SpawningPlace.BOTTOM, 2.00);
        // The female carries her eggs.
        guessed(broods, "greater_blue_ringed_octopus", SpawningPlace.ROCK, 0.50);
        // Bears live young, so there is no spawning place.
        guessed(broods, "bottlenose_dolphin", SpawningPlace.OPEN_WATER, 9.00);
        // No published values looked up.
        guessed(broods, "bala_shark", SpawningPlace.OPEN_WATER, 1.50);
        // Seriously Fish: mature after a little over two years; FishBase: digs its nests in sand and between stones.
        published(broods, "emperor_cichlid", SpawningPlace.BOTTOM, 2.20);
        // It slips its eggs among those that mouthbrooding cichlids take up from the ground, for which there is no word here; its age is an estimate.
        guessed(broods, "cuckoo_catfish", SpawningPlace.BOTTOM, 1.50);
        // FishBase: lays its eggs on rock, in holes; the age is an estimate after its size.
        estimated(broods, "princess_cichlid", SpawningPlace.ROCK, 1.00);
        // A mouthbrooder; the age is an estimate after its size.
        estimated(broods, "white_spotted_cichlid", SpawningPlace.BOTTOM, 1.50);
        // A mouthbrooder that spawns in open water, where the female catches the falling eggs; the age is an estimate after its size.
        estimated(broods, "sardine_cichlid", SpawningPlace.OPEN_WATER, 1.00);
        // Harris 1986: males from 3 years, females from 5 or 6; eggs that sink, in estuaries.
        published(broods, "australian_bass", SpawningPlace.BOTTOM, 4.50);
        // ACT Scientific Committee: males from 3 years, females from 5; its eggs drift.
        published(broods, "silver_perch", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase: over soft ground in the shallows, the male fans the eggs; the age is an estimate after its size.
        estimated(broods, "spangled_perch", SpawningPlace.BOTTOM, 1.00);
        // Rainbowfish hang their eggs on plants; the age is an estimate after the eastern rainbowfish.
        estimated(broods, "boesemans_rainbowfish", SpawningPlace.PLANTS, 1.00);
        // FishBase: on rock and wood, guarded by the male; the age is an estimate after its size.
        estimated(broods, "purple_spotted_gudgeon", SpawningPlace.ROCK, 1.00);
        // Buries its eggs in the gravel of rivers as all Pacific salmon do; the age is an estimate.
        estimated(broods, "coho_salmon", SpawningPlace.BOTTOM, 3.00);
        // FishBase: 18 months in the sea, then to the gravel of riffles; all come back at two years.
        published(broods, "pink_salmon", SpawningPlace.BOTTOM, 2.00);
        // US Fish and Wildlife Service: from 3 to 5 years; over cobble and boulders.
        published(broods, "humpback_chub", SpawningPlace.BOTTOM, 4.00);
        // California Department of Fish and Wildlife and FishBase: from 3 or 4 years; buries its eggs in gravel.
        published(broods, "golden_trout", SpawningPlace.BOTTOM, 3.50);
        // From 2 or 3 years; Crain and Moyle: near water plants, where the male guards a place.
        published(broods, "sacramento_perch", SpawningPlace.PLANTS, 2.50);
        // Males from 5 years, females from 6; that it uses gravel is an estimate after other suckers.
        estimated(broods, "chinese_sucker", SpawningPlace.BOTTOM, 5.50);
        // FishBase: under a nest of bubbles that the male guards, for which there is no word here; it floats among plants. The age is an estimate.
        guessed(broods, "paradise_fish", SpawningPlace.PLANTS, 0.50);
        // Scatters its eggs among plants; the age is an estimate after its size.
        estimated(broods, "white_cloud_mountain_minnow", SpawningPlace.PLANTS, 0.50);
        // Spawns in rivers in summer; mature at about 6 years. That its eggs drift as those of its relatives do is an estimate.
        estimated(broods, "yellowcheek", SpawningPlace.OPEN_WATER, 6.00);
        // Mature from one year on (Lake Ce); FishBase: the male digs a nest hole in clay and guards eggs and young.
        published(broods, "yellow_catfish", SpawningPlace.BOTTOM, 1.50);
        // Mature after three to five years. The female carries her eggs under the tail over the winter.
        estimated(broods, "noble_crayfish", SpawningPlace.BOTTOM, 4.00);
        // The female carries her eggs. The age is an estimate; it lives for two to five years.
        guessed(broods, "common_prawn", SpawningPlace.BOTTOM, 1.00);
        // Hangs strings of eggs on rocks and other firm things; matures at 16 to 23 cm within about a year.
        published(broods, "european_squid", SpawningPlace.ROCK, 1.00);
        // Wraps each egg in the leaf of a water plant; matures at two to five years.
        published(broods, "alpine_newt", SpawningPlace.PLANTS, 3.00);
        // Digs its nest on land; matures at five to six years.
        published(broods, "european_pond_turtle", SpawningPlace.LAND, 5.50);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "red_starfish", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase, Australian Museum: eggs on the ground, guarded by the male. The age is an estimate.
        estimated(broods, "southern_blue_devil", SpawningPlace.ROCK, 5.00);
        // Fishes of Australia: mature as females in their first year. We found no source for the place, so it is that of related wrasses.
        guessed(broods, "senator_wrasse", SpawningPlace.OPEN_WATER, 1.00);
        // Bears live young, up to 37 at a time, so that the guide must not say that it spawns somewhere. The age is an estimate.
        guessed(broods, "spotted_wobbegong", SpawningPlace.OPEN_WATER, 10.00);
        // Wikipedia: mature at 3 to 4 years; FishBase: spawns offshore from late summer to winter.
        published(broods, "king_george_whiting", SpawningPlace.OPEN_WATER, 3.50);
        // Neither place nor age found; both follow related fish.
        guessed(broods, "mado", SpawningPlace.OPEN_WATER, 2.00);
        // Neither place nor age found.
        guessed(broods, "pineconefish", SpawningPlace.OPEN_WATER, 2.00);
        // The young live below drifting seaweed (FishBase). Place and age are estimates.
        guessed(broods, "barred_knifejaw", SpawningPlace.OPEN_WATER, 3.00);
        // NPFC: spawns from 8 months after hatching; Hokkaido University: eggs on drifting brown algae.
        published(broods, "pacific_saury", SpawningPlace.PLANTS, 0.70);
        // Spawns from March to June in shallow water (West Sea of Korea). The age is an estimate from its length at maturity.
        estimated(broods, "olive_flounder", SpawningPlace.OPEN_WATER, 3.00);
        // Prefectures of Nagasaki and Oita, Honda: sticky eggs laid in a nest on sand. The age is an estimate.
        estimated(broods, "threadsail_filefish", SpawningPlace.BOTTOM, 1.50);
        // Wikipedia and FishBase: feeds and breeds on a shallow ledge of limestone; mature within months, no figure settled.
        estimated(broods, "devils_hole_pupfish", SpawningPlace.ROCK, 0.30);
        // Nothing published; it grows very slowly.
        guessed(broods, "iporanga_blind_catfish", SpawningPlace.BOTTOM, 5.00);
        // Nothing published.
        guessed(broods, "somali_cavefish", SpawningPlace.BOTTOM, 2.00);
        // Nothing published.
        guessed(broods, "blind_gudgeon", SpawningPlace.ROCK, 1.50);
        // FishBase: swims upstream to spawn over gravel, mature at 54 cm; the age is an estimate.
        estimated(broods, "ripon_barbel", SpawningPlace.BOTTOM, 4.00);
        // FishBase: spawns over flooded grass when the rains begin, mature at 15 cm; the age is an estimate.
        estimated(broods, "ningu", SpawningPlace.PLANTS, 1.50);
        // FishBase: the male clears a nest, the female broods the eggs in her mouth; the age is an estimate.
        estimated(broods, "southern_mouthbrooder", SpawningPlace.BOTTOM, 0.60);
        // Wikipedia: mature at 30 cm, when it is almost seven years old; FishBase: gravel beds after the first rains.
        published(broods, "smallmouth_yellowfish", SpawningPlace.BOTTOM, 7.00);
        // FishBase: large numbers gather in shallow rocky rapids in summer; the age is an estimate.
        estimated(broods, "orange_river_mudfish", SpawningPlace.ROCK, 3.00);
        // Nothing published.
        guessed(broods, "rock_catfish", SpawningPlace.ROCK, 3.00);
        // A review of 2023: spawns on stones in the shallows, mature after its second year.
        published(broods, "snow_trout", SpawningPlace.BOTTOM, 2.00);
        // No place published; the age is an estimate from its size.
        guessed(broods, "sucker_head", SpawningPlace.BOTTOM, 1.00);
        // FishBase: the father broods eggs and fry in his mouth, so there is no spawning place; the age is an estimate.
        guessed(broods, "dwarf_snakehead", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: mature at one to two years, eggs among water plants.
        published(broods, "pejerrey", SpawningPlace.PLANTS, 1.50);
        // Spawns in the open river after long journeys; the age is an estimate from its length at maturity.
        estimated(broods, "streaked_prochilod", SpawningPlace.OPEN_WATER, 2.00);
        // Swims upriver to spawn, mature at 65 cm; the age is an estimate.
        estimated(broods, "spotted_sorubim", SpawningPlace.OPEN_WATER, 3.00);
        // FishBase: lays its eggs on a stone or wood, both parents guard them; the age is an estimate.
        estimated(broods, "chanchito", SpawningPlace.ROCK, 1.00);
        // Sheds its eggs into the water, where they sink; the age is an estimate, it lives for up to six years.
        estimated(broods, "antarctic_krill", SpawningPlace.OPEN_WATER, 2.50);
        // No settled figure; a smaller relative matures at four to five years.
        guessed(broods, "black_rockcod", SpawningPlace.OPEN_WATER, 6.00);
        // Guards its eggs in a nest among stones for months; the age is an estimate, it lives for up to nine years.
        estimated(broods, "antarctic_spiny_plunderfish", SpawningPlace.ROCK, 4.00);
        // Sheds its eggs into the water; it grows slowly, and the age is an estimate.
        estimated(broods, "antarctic_sea_star", SpawningPlace.OPEN_WATER, 5.00);
        // Mature at 3 to 5 years; spawns over gravel or plants.
        published(broods, "ide", SpawningPlace.BOTTOM, 4.00);
        // Lays its eggs among plants and on gravel; its age at maturity is estimated from a life of up to five years.
        estimated(broods, "spined_loach", SpawningPlace.PLANTS, 2.00);
        // Strings of eggs round the stems of plants, which the male guards; mature at one year.
        published(broods, "sunbleak", SpawningPlace.PLANTS, 1.00);
        // Eggs deep in gravel under a swift current; its age at maturity is an estimate.
        estimated(broods, "schneider", SpawningPlace.BOTTOM, 2.00);
        // Spawns over the gravel of rivers; mature at 3 to 7 years.
        published(broods, "allis_shad", SpawningPlace.BOTTOM, 5.00);
        // Folds each egg into a leaf; half of the females are mature at 3 years, of the males at 2 (Orchard and others 2018).
        published(broods, "great_crested_newt", SpawningPlace.PLANTS, 3.00);
        // Spawns in deeper water of the sea; its age at maturity is estimated from the 22 cm at which it is mature.
        estimated(broods, "european_flounder", SpawningPlace.OPEN_WATER, 3.00);
        // Eggs drift in the open water; its age at maturity is estimated from the 14.8 cm at which it is mature.
        estimated(broods, "european_pilchard", SpawningPlace.OPEN_WATER, 2.00);
        // Pairs rise together and release drifting eggs; its age at maturity is an estimate.
        estimated(broods, "common_dragonet", SpawningPlace.OPEN_WATER, 2.00);
        // Seabreams spawn in open water; it is mature at 14 cm, and females become males in their third year.
        estimated(broods, "common_pandora", SpawningPlace.OPEN_WATER, 2.00);
        // Its eggs drift; its age at maturity is estimated from the 16 cm at which it is mature.
        estimated(broods, "atlantic_stargazer", SpawningPlace.OPEN_WATER, 3.00);
        // Bears live young; mature at 3 to 4 years.
        guessed(broods, "harbour_porpoise", SpawningPlace.OPEN_WATER, 3.50);
        // FishBase: mature at 8-10 years. It bears live young, in mouths of rivers.
        guessed(broods, "largetooth_sawfish", SpawningPlace.OPEN_WATER, 9.00);
        // Nests in gravel; some five years as a larva and one to two at sea (FishBase: at most 11 years).
        published(broods, "sea_lamprey", SpawningPlace.BOTTOM, 7.00);
        // Lays 20 to 30 large eggs with hooks on the ground; its age is unknown.
        estimated(broods, "atlantic_hagfish", SpawningPlace.BOTTOM, 5.00);
        // Lays egg cases of 17 cm; the age is about that found off Ireland, and the ground it lays on an estimate.
        estimated(broods, "rabbit_fish", SpawningPlace.BOTTOM, 11.00);
        // Eggs and larvae drift; its age is unknown.
        estimated(broods, "giant_oarfish", SpawningPlace.OPEN_WATER, 4.00);
        // Nobody has seen a pregnant one; the age is an estimate.
        guessed(broods, "goblin_shark", SpawningPlace.OPEN_WATER, 16.00);
        // Bears live young, perhaps after more than three years; the age is an estimate.
        guessed(broods, "frilled_shark", SpawningPlace.OPEN_WATER, 12.00);
        // Bears two to four live young; ages of maturity from three to thirteen years are published.
        guessed(broods, "common_thresher", SpawningPlace.OPEN_WATER, 5.00);
        // Nobody has seen a pregnant one; the age is an estimate.
        guessed(broods, "megamouth_shark", SpawningPlace.OPEN_WATER, 13.00);
        // Bears up to 3000 live larvae; the age is an estimate.
        guessed(broods, "baikal_oilfish", SpawningPlace.OPEN_WATER, 4.00);
        // The male carries some 250 eggs under his tail.
        guessed(broods, "leafy_seadragon", SpawningPlace.OPEN_WATER, 2.00);
        // Its eggs drift; the age is an estimate.
        estimated(broods, "live_sharksucker", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: probably spawns in spring; the age is an estimate.
        estimated(broods, "opah", SpawningPlace.OPEN_WATER, 4.00);
        // The female carries her eggs under the tail for most of a year. The age is an estimate.
        estimated(broods, "european_lobster", SpawningPlace.ROCK, 6.00);
        // The female carries her eggs under the tail. The age is an estimate.
        estimated(broods, "european_spiny_lobster", SpawningPlace.ROCK, 5.00);
        // Sheds its eggs into the water. The age is an estimate.
        estimated(broods, "purple_sea_urchin", SpawningPlace.OPEN_WATER, 2.00);
        // Sheds its eggs into the water. The age is an estimate.
        estimated(broods, "red_sea_urchin", SpawningPlace.OPEN_WATER, 3.00);
        // Sheds its eggs into the water. It grows very slowly; the age is an estimate.
        estimated(broods, "antarctic_sea_urchin", SpawningPlace.OPEN_WATER, 8.00);
        // Rears up and sheds its eggs into the water. The age is an estimate.
        estimated(broods, "tubular_sea_cucumber", SpawningPlace.OPEN_WATER, 3.00);
        // Sheds millions of eggs into the water. The age is an estimate.
        estimated(broods, "crown_of_thorns_starfish", SpawningPlace.OPEN_WATER, 2.00);
        // Comes to sandy beaches at spring tide to bury its eggs, which it does not do here. It takes about ten years to mature; the age is an estimate.
        estimated(broods, "atlantic_horseshoe_crab", SpawningPlace.BOTTOM, 10.00);
        // The female carries her eggs inside the shell. The age is an estimate.
        estimated(broods, "common_hermit_crab", SpawningPlace.BOTTOM, 1.00);
        // The female carries her eggs for one to two years. The age is an estimate.
        estimated(broods, "snow_crab", SpawningPlace.BOTTOM, 6.00);
        // The female carries her eggs in a pouch under her body. The age is an estimate.
        estimated(broods, "giant_isopod", SpawningPlace.BOTTOM, 5.00);
        // Sheds eggs and sperm into the water. The age is an estimate.
        estimated(broods, "great_scallop", SpawningPlace.OPEN_WATER, 2.50);
        // FishBase tm=1-3; spawns in shallow, weedy margins.
        published(broods, "common_carp", SpawningPlace.PLANTS, 2.00);
        // FishBase tells neither; it spawns in the open sea, and the age is an estimate.
        guessed(broods, "atlantic_blue_marlin", SpawningPlace.OPEN_WATER, 3.00);
        // Nothing is published for it; relatives guard their eggs on the deep sea floor.
        guessed(broods, "blobfish", SpawningPlace.BOTTOM, 5.00);
        // FishBase: lays eggs; the larvae drift. Its age is an estimate.
        estimated(broods, "pacific_barreleye", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: mature after 3 to 5 years, spawns in shallow coastal water, and the larvae drift.
        published(broods, "common_sole", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase tm=7. It bears live young, so no place is told.
        guessed(broods, "oceanic_whitetip_shark", SpawningPlace.OPEN_WATER, 7.00);
        // Wikipedia: males at 5 to 7 years, females at 7 to 10. It bears live young, so no place is told.
        guessed(broods, "sand_tiger_shark", SpawningPlace.OPEN_WATER, 7.00);
        // FishBase: lays large egg cases, which end up on the bottom. Its age is an estimate.
        estimated(broods, "zebra_shark", SpawningPlace.BOTTOM, 7.00);
        // FishBase: planktonic eggs, resilience under 15 months. Its age is an estimate.
        estimated(broods, "tropical_two_wing_flyingfish", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: pelagic eggs, resilience under 15 months. Its age is an estimate.
        estimated(broods, "pilot_fish", SpawningPlace.OPEN_WATER, 1.00);
        // Florida Museum: mature at 2 years; FishBase tm=2-4.5. The eggs drift.
        published(broods, "northern_red_snapper", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: eggs on smooth rocks, guarded. Its age is an estimate.
        estimated(broods, "common_pleco", SpawningPlace.ROCK, 2.00);
        // Mature at three to five years; bears a single live calf, so the guide names no spawning place.
        guessed(broods, "west_indian_manatee", SpawningPlace.OPEN_WATER, 4.00);
        // Animal Diversity Web: mature at about five years; bears a single live calf, so the guide names no spawning place.
        guessed(broods, "amazon_river_dolphin", SpawningPlace.OPEN_WATER, 5.00);
        // Mature at about ten years; bears a single live calf, so the guide names no spawning place.
        guessed(broods, "ganges_river_dolphin", SpawningPlace.OPEN_WATER, 10.00);
        // Mature at five to six years; the male guards the eggs in a hollow under water.
        published(broods, "chinese_giant_salamander", SpawningPlace.ROCK, 5.50);
        // Mature at five to eight years; the male guards the eggs under a flat rock.
        published(broods, "hellbender", SpawningPlace.ROCK, 6.50);
        // Voituron et al. 2010: mature at 15.6 years; glues its eggs under stones and guards them.
        published(broods, "olm", SpawningPlace.ROCK, 15.00);
        // Mature at four to six years; lays its eggs in a hole on the bank.
        published(broods, "chinese_softshell_turtle", SpawningPlace.LAND, 5.00);
        // Lays its eggs into sandy banks and beaches; no age at maturity is known, so it is an estimate from its size.
        estimated(broods, "african_softshell_turtle", SpawningPlace.LAND, 10.00);
        // Mature at 11 to 13 years; only the female leaves the water, to lay her eggs.
        published(broods, "alligator_snapping_turtle", SpawningPlace.LAND, 12.00);
        // IUCN account of 2008: females mature at about 18 years, males at 16; nests in sandbanks.
        published(broods, "pig_nosed_turtle", SpawningPlace.LAND, 17.00);
        // Breeds from four to eight years on; nests on sandy beaches in large numbers.
        published(broods, "arrau_turtle", SpawningPlace.LAND, 6.00);
        // Dunstan et al. 2011: about 15.5 years. The female glues single eggs to rock.
        published(broods, "chambered_nautilus", SpawningPlace.ROCK, 15.50);
        // Eggs drift in a mass of jelly. It is thought to live a few years; the age at maturity is an estimate.
        estimated(broods, "giant_squid", SpawningPlace.OPEN_WATER, 2.00);
        // Lives one to two years and spawns once; a drifting mass of jelly with up to a million eggs or more.
        published(broods, "humboldt_squid", SpawningPlace.OPEN_WATER, 1.00);
        // Nobody has seen its eggs. Both are estimates after other squid of the open sea.
        guessed(broods, "colossal_squid", SpawningPlace.OPEN_WATER, 3.00);
        // Digs its nest on tropical beaches. Estimates of the age at maturity run from 9 to 29 years.
        estimated(broods, "leatherback_turtle", SpawningPlace.LAND, 16.00);
        // It spawns many times, single eggs into deep water. The age at maturity is an estimate.
        guessed(broods, "vampire_squid", SpawningPlace.OPEN_WATER, 3.00);
        // Its relatives lay single eggs on deep-sea corals all year round. The age at maturity is an estimate.
        guessed(broods, "dumbo_octopus", SpawningPlace.ROCK, 3.00);
        // The mother carries the eggs in her shell. She grows fast and matures early; the age is an estimate.
        guessed(broods, "greater_argonaut", SpawningPlace.OPEN_WATER, 0.50);
        // Sheds eggs and sperm into open water. It lives less than a year; the age at maturity is estimated from that.
        estimated(broods, "melon_comb_jelly", SpawningPlace.OPEN_WATER, 0.25);
        // Sheds a drifting ribbon of eggs in spring. The age at maturity is an estimate.
        estimated(broods, "sea_angel", SpawningPlace.OPEN_WATER, 1.00);
        // Lays strings of eggs on the remains of its prey and on what else drifts. The age at maturity is an estimate.
        estimated(broods, "blue_sea_dragon", SpawningPlace.OPEN_WATER, 0.25);
        // Grows by budding and sets young colonies of four free. The age at maturity is an estimate.
        estimated(broods, "pyrosome", SpawningPlace.OPEN_WATER, 0.25);
        // Bears live young at sea (Wikipedia), so no place to spawn. Age estimated.
        guessed(broods, "yellow_bellied_sea_snake", SpawningPlace.OPEN_WATER, 2.50);
        // Lays its eggs on land; mature at 1.5 to 2.5 years (Animal Diversity Web).
        published(broods, "yellow_lipped_sea_krait", SpawningPlace.LAND, 2.00);
        // FishBase: the male builds a nest under rocks; Lm 16.9 cm, age estimated.
        estimated(broods, "striped_eel_catfish", SpawningPlace.ROCK, 2.00);
        // FishBase: eggs in a hollow in the mud, both parents guard; mature from 12 cm, age estimated.
        estimated(broods, "asian_stinging_catfish", SpawningPlace.BOTTOM, 1.00);
        // Lays its eggs singly in water (Alaska Department of Fish and Game); on plants as its relatives do. Age estimated.
        guessed(broods, "rough_skinned_newt", SpawningPlace.PLANTS, 4.00);
        // Its eggs drift in open water (Wikipedia); FishBase gives Lm 43.3 cm. Age estimated.
        guessed(broods, "silver_cheeked_toadfish", SpawningPlace.OPEN_WATER, 2.50);
        // Its polyps sit on hard ground; where it spawns and at what age is not known.
        guessed(broods, "irukandji_jellyfish", SpawningPlace.OPEN_WATER, 0.50);
        // The female carries her eggs in her front legs. The age is an estimate.
        guessed(broods, "peacock_mantis_shrimp", SpawningPlace.BOTTOM, 1.50);
        // Each of a pair carries eggs under its tail in turn. The age is an estimate.
        guessed(broods, "skunk_cleaner_shrimp", SpawningPlace.ROCK, 0.50);
        // The female carries her eggs under the tail. The age is an estimate.
        guessed(broods, "banded_coral_shrimp", SpawningPlace.ROCK, 0.50);
        // The female carries her eggs under the tail. The age is an estimate.
        guessed(broods, "harlequin_shrimp", SpawningPlace.ROCK, 0.50);
        // Sheds its eggs into the water of the open sea. The age is an estimate.
        guessed(broods, "giant_tiger_prawn", SpawningPlace.OPEN_WATER, 0.80);
        // MarLIN: mature at about one year. The female carries her eggs.
        published(broods, "brown_shrimp", SpawningPlace.BOTTOM, 1.00);
        // The female carries her eggs in her burrow. The age is an estimate.
        estimated(broods, "norway_lobster", SpawningPlace.BOTTOM, 3.00);
        // The female carries her eggs under the tail. The age is an estimate.
        guessed(broods, "mediterranean_slipper_lobster", SpawningPlace.ROCK, 5.00);
        // The female carries her eggs. The age is an estimate.
        guessed(broods, "japanese_spider_crab", SpawningPlace.BOTTOM, 8.00);
        // EOL: mature at five to six years. The female carries her eggs for most of a year.
        published(broods, "red_king_crab", SpawningPlace.BOTTOM, 5.50);
        // The female carries her eggs to the mouth of the bay. The age is an estimate.
        estimated(broods, "blue_crab", SpawningPlace.BOTTOM, 1.20);
        // Ecology 2024, on a relative: the father glues the eggs to the rock. The age is an estimate.
        guessed(broods, "giant_antarctic_sea_spider", SpawningPlace.ROCK, 3.00);
        // Animal Diversity Web: 6-12 months; egg capsules on hard, smooth surfaces.
        published(broods, "geographic_cone_snail", SpawningPlace.ROCK, 0.75);
        // Its relatives lay clusters of capsules on rock (Wikipedia, Charonia); no age published, estimate from its size.
        estimated(broods, "tritons_trumpet", SpawningPlace.ROCK, 4.00);
        // NOAA: mature at 3.5 to 4 years; egg masses on bare sand.
        published(broods, "queen_conch", SpawningPlace.BOTTOM, 3.75);
        // MarLIN: mature at 6 to 10 years; egg masses on stones and shells.
        published(broods, "common_whelk", SpawningPlace.ROCK, 8.00);
        // Mature at 9.7 cm and 2 years in the Gulf of Tunis; the eggs drift.
        published(broods, "annular_seabream", SpawningPlace.OPEN_WATER, 2.00);
        // Females mature at two years; males dig a nest in the ground and the eggs stick there.
        published(broods, "blotched_picarel", SpawningPlace.BOTTOM, 2.00);
        // Males mature at two years; the eggs drift.
        published(broods, "sand_steenbras", SpawningPlace.OPEN_WATER, 2.00);
        // Females mature at four years, males at five; the eggs drift.
        published(broods, "zebra_seabream", SpawningPlace.OPEN_WATER, 4.50);
        // FishBase: first mature at three years; the eggs drift.
        published(broods, "red_porgy", SpawningPlace.OPEN_WATER, 3.00);
        // FishBase: first mature at 15 cm; the eggs drift. The age is an estimate.
        estimated(broods, "axillary_seabream", SpawningPlace.OPEN_WATER, 2.00);
        // Mature at four to five years; the eggs drift.
        published(broods, "blackspot_seabream", SpawningPlace.OPEN_WATER, 4.50);
        // Large males build a nest of algae and guard the eggs. They breed in their first years; the exact age is an estimate.
        estimated(broods, "ocellated_wrasse", SpawningPlace.PLANTS, 1.00);
        // Mature at one year; the male builds a nest of algae, where one or two females spawn.
        published(broods, "five_spotted_wrasse", SpawningPlace.PLANTS, 1.00);
        // The male builds a nest of plants and guards the eggs; the age is an estimate.
        estimated(broods, "grey_wrasse", SpawningPlace.PLANTS, 1.00);
        // Wikipedia: mature probably at three years. A pair makes a dish-shaped nest among plants, and the male guards the eggs.
        published(broods, "green_wrasse", SpawningPlace.PLANTS, 3.00);
        // Mature at two years; eggs are laid among rocks and seagrass in a dish-shaped nest that the male guards.
        published(broods, "brown_wrasse", SpawningPlace.PLANTS, 2.00);
        // Neither place nor age is confirmed; its eggs probably drift, as those of its relatives do.
        guessed(broods, "pearly_razorfish", SpawningPlace.OPEN_WATER, 1.50);
        // Males guard the eggs of several females in a crevice for about a month (FishBase); the age is an estimate.
        estimated(broods, "tompot_blenny", SpawningPlace.ROCK, 2.00);
        // Males guard the eggs of several females in a hole in the rock (Zander 1986); the age is an estimate.
        estimated(broods, "sphinx_blenny", SpawningPlace.ROCK, 1.00);
        // Gobies of its genus stick their eggs under stones, where the male guards them; the age is an estimate.
        estimated(broods, "red_mouthed_goby", SpawningPlace.ROCK, 2.00);
        // Mature at two to three years, eggs under boulders guarded by the male (Marine Life Information Network).
        published(broods, "giant_goby", SpawningPlace.ROCK, 2.00);
        // Gobies of its genus stick their eggs under stones, where the male guards them; the age is an estimate.
        estimated(broods, "incognito_goby", SpawningPlace.ROCK, 1.00);
        // The male carries the eggs in a pouch and gives birth to the young, so it spawns nowhere; the age is a guess.
        guessed(broods, "broadnosed_pipefish", SpawningPlace.OPEN_WATER, 1.00);
        // Spawns from May to July (FishBase); that its eggs drift, as those of other sea basses do, and the age are estimates.
        estimated(broods, "comber", SpawningPlace.OPEN_WATER, 2.00);
        // Lays its eggs in a drifting clump of slime in July and August (FishBase); the age is an estimate.
        estimated(broods, "black_scorpionfish", SpawningPlace.OPEN_WATER, 2.00);
        // Spawns from January to May (Wikipedia); that its eggs drift and the age are estimates.
        guessed(broods, "forkbeard", SpawningPlace.OPEN_WATER, 3.00);
        // Nests in hollows in the sand, which are guarded (FishBase); the age is an estimate.
        estimated(broods, "grey_triggerfish", SpawningPlace.BOTTOM, 2.00);
        // Its young drift in the open sea (FishBase); that its eggs do so too and the age are estimates.
        guessed(broods, "wreckfish", SpawningPlace.OPEN_WATER, 10.00);
        // Bears 3 to 32 live young (Wikipedia); the age is an estimate.
        guessed(broods, "marbled_electric_ray", SpawningPlace.OPEN_WATER, 5.00);
        // Bears 3 to 7 live young (Wikipedia); the age is an estimate.
        guessed(broods, "common_eagle_ray", SpawningPlace.OPEN_WATER, 5.00);
        // We found no source on its spawning; place and age are estimates.
        guessed(broods, "flying_gurnard", SpawningPlace.OPEN_WATER, 2.00);
        // Bears 7 to 25 live young (Wikipedia); the age is an estimate.
        guessed(broods, "angelshark", SpawningPlace.OPEN_WATER, 8.00);
        // Spawns at sea in winter (FishBase); the age is an estimate.
        estimated(broods, "thicklip_grey_mullet", SpawningPlace.OPEN_WATER, 4.00);
        // Spawns at sea from July to November, and its eggs drift (FishBase); the age is an estimate.
        estimated(broods, "golden_grey_mullet", SpawningPlace.OPEN_WATER, 3.00);
        // Its eggs drift (FishBase); the age is an estimate.
        estimated(broods, "leerfish", SpawningPlace.OPEN_WATER, 4.00);
        // Spawns when the water is warmest, and its eggs drift (FishBase); the age is an estimate.
        estimated(broods, "little_tunny", SpawningPlace.OPEN_WATER, 3.00);
        // Over the ground of large rivers; males 12 to 14 years, females 16 to 18.
        published(broods, "european_sturgeon", SpawningPlace.BOTTOM, 15.00);
        // FishBase: 2-4 years; the eggs stick to gravel.
        published(broods, "rhone_streber", SpawningPlace.ROCK, 3.00);
        // Over gravel as its relatives do; the age is an estimate.
        estimated(broods, "mediterranean_barbel", SpawningPlace.BOTTOM, 3.00);
        // FishBase: over gravel in fast water; the age is that of its Italian relative, 2-3 years.
        estimated(broods, "souffia", SpawningPlace.BOTTOM, 2.50);
        // FishBase: 1 year; under a large stone, where the male guards the eggs.
        published(broods, "freshwater_blenny", SpawningPlace.ROCK, 1.00);
        // Pits in gravel; it lives up to 7 years, nearly all of them as a larva, and spawns once.
        estimated(broods, "european_brook_lamprey", SpawningPlace.BOTTOM, 6.00);
        // The male hangs a nest between plants; the age is an estimate.
        estimated(broods, "ninespine_stickleback", SpawningPlace.PLANTS, 1.00);
        // FishBase: on sand and gravel, in fast water; 3-4 years in the Baltic.
        published(broods, "european_smelt", SpawningPlace.BOTTOM, 3.50);
        // 1-3 years in Illinois; a nest on the ground, guarded by the parents.
        published(broods, "black_bullhead", SpawningPlace.BOTTOM, 2.00);
        // 2-3 years; the male digs and guards a nest in sand or gravel.
        published(broods, "rock_bass", SpawningPlace.BOTTOM, 2.50);
        // FishBase: on gravel in a strong current; males 3-7 years, females 4-12.
        published(broods, "sterlet", SpawningPlace.BOTTOM, 6.50);
        // FishBase: 1-2 years; in cavities, where the male guards the eggs.
        published(broods, "western_tubenose_goby", SpawningPlace.ROCK, 1.50);
        // The male builds a nest of seaweed in a crevice and guards it; the age is an estimate.
        estimated(broods, "corkwing_wrasse", SpawningPlace.PLANTS, 2.00);
        // Wikipedia: mature at two years; spawns in mid water, and the eggs drift.
        published(broods, "goldsinny_wrasse", SpawningPlace.OPEN_WATER, 2.00);
        // Spawns in a nest of seaweed, which the male guards; the age is an estimate.
        estimated(broods, "rock_cook", SpawningPlace.PLANTS, 2.00);
        // Wikipedia: can breed before it is two years old; cod-like fish release drifting eggs.
        published(broods, "pouting", SpawningPlace.OPEN_WATER, 2.00);
        // Wikipedia: mature at 4 to 9 years; the eggs drift.
        published(broods, "saithe", SpawningPlace.OPEN_WATER, 5.00);
        // Wikipedia: mature at 5 to 6 years; the eggs drift.
        published(broods, "ling", SpawningPlace.OPEN_WATER, 5.00);
        // Lays its eggs in a ball under a stone or in an empty shell and guards them; the age is an estimate.
        estimated(broods, "rock_gunnel", SpawningPlace.ROCK, 2.00);
        // Wikipedia: mature at two years; lays its eggs under rocks, where the male guards those of several females.
        published(broods, "shanny", SpawningPlace.ROCK, 2.00);
        // Lays its eggs among algae in early spring, and the adults guard them; the age is an estimate.
        estimated(broods, "long_spined_sea_scorpion", SpawningPlace.PLANTS, 2.00);
        // Parrotfish release drifting eggs into the open water; the age is an estimate.
        estimated(broods, "mediterranean_parrotfish", SpawningPlace.OPEN_WATER, 2.00);
        // Combers release drifting eggs; the age is an estimate.
        estimated(broods, "brown_comber", SpawningPlace.OPEN_WATER, 2.00);
        // The male guards the eggs of several females in a hole or an empty shell; the age is an estimate.
        estimated(broods, "peacock_blenny", SpawningPlace.ROCK, 1.00);
        // The male guards the eggs on the rock among algae; the age is an estimate.
        estimated(broods, "red_black_triplefin", SpawningPlace.ROCK, 1.00);
        // The male guards the eggs under stones or shells; the age is an estimate.
        estimated(broods, "black_goby", SpawningPlace.ROCK, 2.00);
        // The eggs drift in the open water; the age is an estimate.
        estimated(broods, "longspine_snipefish", SpawningPlace.OPEN_WATER, 2.00);
        // The eggs drift in the open water; the age is an estimate.
        estimated(broods, "derbio", SpawningPlace.OPEN_WATER, 2.00);
        // The eggs drift in the open water; the age is an estimate.
        estimated(broods, "atlantic_horse_mackerel", SpawningPlace.OPEN_WATER, 3.00);
        // The eggs drift in the open water; the age is an estimate.
        estimated(broods, "shi_drum", SpawningPlace.OPEN_WATER, 3.00);
        // The eggs drift in the open water; the age is an estimate.
        estimated(broods, "red_bandfish", SpawningPlace.OPEN_WATER, 2.00);
        // It fastens its egg cases to seaweed; the age is an estimate.
        estimated(broods, "nursehound", SpawningPlace.PLANTS, 5.00);
        // It bears live young, so no place is told; the age is an estimate.
        guessed(broods, "starry_smooth_hound", SpawningPlace.OPEN_WATER, 5.00);
        // It bears live young, so no place is told; the age is an estimate.
        guessed(broods, "tope_shark", SpawningPlace.OPEN_WATER, 11.00);
        // It bears live young, so no place is told; the age is a guess.
        guessed(broods, "bluntnose_sixgill_shark", SpawningPlace.OPEN_WATER, 18.00);
        // It bears live young, so no place is told; the age is an estimate.
        guessed(broods, "porbeagle", SpawningPlace.OPEN_WATER, 13.00);
        // It bears live young, so no place is told; the age is a guess.
        guessed(broods, "smooth_hammerhead", SpawningPlace.OPEN_WATER, 10.00);
        // It lays egg capsules on the bottom; the age is an estimate.
        estimated(broods, "undulate_ray", SpawningPlace.BOTTOM, 8.00);
        // It bears live young, so no place is told; the age is a guess.
        guessed(broods, "spiny_butterfly_ray", SpawningPlace.OPEN_WATER, 5.00);
        // The females carry their eggs about; the age is an estimate.
        guessed(broods, "spiny_spider_crab", SpawningPlace.BOTTOM, 2.00);
        // Mature at about one and a half years (Scottish stock assessment); the females carry their eggs about.
        estimated(broods, "velvet_crab", SpawningPlace.BOTTOM, 1.50);
        // The females carry their eggs about; the age is an estimate.
        guessed(broods, "warty_crab", SpawningPlace.BOTTOM, 2.00);
        // The females carry their eggs about; the age is an estimate.
        guessed(broods, "great_red_hermit_crab", SpawningPlace.BOTTOM, 1.50);
        // The females carry their eggs about; the age is an estimate.
        guessed(broods, "spiny_squat_lobster", SpawningPlace.BOTTOM, 1.50);
        // Most spawn within their second year (Wikipedia); the females carry the eggs in front of the mouth.
        estimated(broods, "spot_tail_mantis_shrimp", SpawningPlace.BOTTOM, 1.50);
        // Place and age are estimates.
        guessed(broods, "musky_octopus", SpawningPlace.ROCK, 1.00);
        // Place and age are estimates.
        guessed(broods, "atlantic_white_spotted_octopus", SpawningPlace.ROCK, 1.00);
        // FishBase: spawns in groups, the eggs drift; mature with 1 to 2 years.
        published(broods, "convict_surgeonfish", SpawningPlace.OPEN_WATER, 1.50);
        // FishBase: the eggs drift; the age is an estimate.
        estimated(broods, "moon_wrasse", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: the male guards the eggs at the foot of the coral; the age is an estimate.
        estimated(broods, "humbug_damselfish", SpawningPlace.ROCK, 1.00);
        // FishBase: the eggs drift; the age is an estimate.
        estimated(broods, "redbelly_yellowtail_fusilier", SpawningPlace.OPEN_WATER, 3.00);
        // The eggs drift; the age is an estimate.
        estimated(broods, "bigeye_trevally", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase: the female guards a nest in the sand; the age is an estimate.
        estimated(broods, "titan_triggerfish", SpawningPlace.BOTTOM, 4.00);
        // It bears live young, so no place is told; the age is a guess.
        guessed(broods, "scalloped_hammerhead", SpawningPlace.OPEN_WATER, 13.00);
        // It bears live young, so no place is told; the age is a guess.
        guessed(broods, "silky_shark", SpawningPlace.OPEN_WATER, 9.00);
        // It bears live young, so no place is told; the age is a guess.
        guessed(broods, "bluespotted_maskray", SpawningPlace.OPEN_WATER, 4.00);
        // The female carries her eggs under the tail. The age is an estimate.
        estimated(broods, "painted_spiny_lobster", SpawningPlace.ROCK, 3.00);
        // The female carries her eggs; mature at about one year.
        published(broods, "flower_crab", SpawningPlace.BOTTOM, 1.00);
        // Its larvae become polyps on hard ground, which is left out here.
        guessed(broods, "spotted_jelly", SpawningPlace.OPEN_WATER, 0.50);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "blue_starfish", SpawningPlace.OPEN_WATER, 2.00);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "long_spined_sea_urchin", SpawningPlace.OPEN_WATER, 1.50);
        // Hangs capsules of eggs on rocks, coral and plants; mature within about four months.
        published(broods, "bigfin_reef_squid", SpawningPlace.ROCK, 0.33);
        // Lays its eggs on a hard place and guards them; the age is an estimate.
        estimated(broods, "speckled_peacock_bass", SpawningPlace.ROCK, 2.00);
        // Migrates up the rivers and sheds its eggs into the current; the age is an estimate.
        estimated(broods, "piraiba", SpawningPlace.OPEN_WATER, 5.00);
        // Hardly known in the wild; place and age are guesses.
        guessed(broods, "black_ghost_knifefish", SpawningPlace.PLANTS, 1.00);
        // It bears live young, so no place is told; the age is an estimate.
        guessed(broods, "white_blotched_river_stingray", SpawningPlace.OPEN_WATER, 4.00);
        // Scatters its eggs among plants in the tank; the age is an estimate.
        estimated(broods, "rummy_nose_tetra", SpawningPlace.PLANTS, 0.80);
        // Scatters its eggs among plants; the age is an estimate.
        estimated(broods, "silver_dollar", SpawningPlace.PLANTS, 1.00);
        // FishBase: the eggs drift; mature with about 2 years.
        published(broods, "european_sprat", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: the eggs drift; mature between 1 and 5 years.
        published(broods, "blue_whiting", SpawningPlace.OPEN_WATER, 3.00);
        // FishBase: the eggs drift; it matures within its first year, at an age we estimate.
        estimated(broods, "bay_anchovy", SpawningPlace.OPEN_WATER, 0.50);
        // FishBase: the eggs drift; mature with 1 to 2 years.
        published(broods, "japanese_anchovy", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: the eggs drift; mature with 2 to 3 years.
        published(broods, "chub_mackerel", SpawningPlace.OPEN_WATER, 2.50);
        // Its larvae become polyps on hard ground, which is left out here.
        guessed(broods, "nomuras_jellyfish", SpawningPlace.OPEN_WATER, 0.50);
        // FishBase: the eggs drift; the age is an estimate.
        estimated(broods, "indian_mackerel", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: the eggs drift; mature with about 2 years.
        published(broods, "indian_oil_sardine", SpawningPlace.OPEN_WATER, 2.00);
        // It matures within its first year; where it spawns is not told.
        guessed(broods, "silver_cyprinid", SpawningPlace.OPEN_WATER, 0.80);
        // FishBase: tm 1.5; both parents guard a floating nest among plants. The place is taken from that.
        estimated(broods, "striped_snakehead", SpawningPlace.PLANTS, 1.50);
        // FishBase: tm 1; the eggs float and nobody guards them.
        estimated(broods, "climbing_perch", SpawningPlace.OPEN_WATER, 1.00);
        // FishBase: tm 1; lays its eggs in a hollow it digs in the bank or the bottom.
        estimated(broods, "walking_catfish", SpawningPlace.BOTTOM, 1.00);
        // FishBase: the male guards the eggs, which stick to wood or other hard things; the age is an estimate.
        estimated(broods, "clown_featherback", SpawningPlace.ROCK, 3.00);
        // FishBase: tm 3 to 4; the male carries the eggs in his mouth, so they lie nowhere.
        estimated(broods, "asian_arowana", SpawningPlace.OPEN_WATER, 3.50);
        // FishBase assumes tm 5 to 10; it migrates to spawn.
        guessed(broods, "giant_barb", SpawningPlace.OPEN_WATER, 7.00);
        // FishBase: tm 4 to 5; the sticky eggs cling to roots in the river.
        estimated(broods, "iridescent_shark", SpawningPlace.PLANTS, 4.50);
        // FishBase: lays eggs, in pairs; that they go among plants is seen in aquariums, and the age is an estimate.
        estimated(broods, "kuhli_loach", SpawningPlace.PLANTS, 2.00);
        // FishBase: tm 2; spawns in rivers during the monsoon.
        published(broods, "hilsa_shad", SpawningPlace.OPEN_WATER, 2.00);
        // The female carries her eggs to brackish water; the age is an estimate.
        estimated(broods, "giant_river_prawn", SpawningPlace.BOTTOM, 0.50);
        // FishBase: tm 3 to 5; spawns in strong currents, the eggs drift.
        published(broods, "bighead_carp", SpawningPlace.OPEN_WATER, 4.00);
        // FishBase: tm 3 to 9; spawns in turbulent rivers, the eggs drift.
        published(broods, "black_carp", SpawningPlace.OPEN_WATER, 6.00);
        // FishBase: mature at 2 years, floating eggs; the parents clear a nest among water plants.
        published(broods, "northern_snakehead", SpawningPlace.PLANTS, 2.00);
        // Spawns over gravel in the shallows; the age is an estimate.
        estimated(broods, "pale_chub", SpawningPlace.BOTTOM, 2.00);
        // SeaLifeBase: walks down to brackish water, where the female carries her eggs; the age is an estimate.
        estimated(broods, "chinese_mitten_crab", SpawningPlace.BOTTOM, 2.00);
        // Mature at about two months (Wikipedia); the female carries her eggs, among plants.
        estimated(broods, "cherry_shrimp", SpawningPlace.PLANTS, 0.20);
        // FishBase: 5 to 15 eggs, which the female carries in her mouth; the age is an estimate.
        estimated(broods, "duboisi_cichlid", SpawningPlace.ROCK, 1.50);
        // FishBase: the female carries the eggs in her mouth; the age is an estimate.
        estimated(broods, "livingstones_cichlid", SpawningPlace.BOTTOM, 2.00);
        // Pairs guard their eggs in a crevice; the age is an estimate.
        estimated(broods, "golden_julie", SpawningPlace.ROCK, 1.00);
        // The female carries the eggs in her mouth; the age is an estimate.
        estimated(broods, "red_zebra_cichlid", SpawningPlace.ROCK, 1.00);
        // Spawns over a crater of sand, then the female carries the eggs in her mouth; the age is an estimate.
        estimated(broods, "featherfin_cichlid", SpawningPlace.BOTTOM, 2.00);
        // FishBase: tm 2 to 3; that it spawns on the bottom is an estimate.
        estimated(broods, "semutundu", SpawningPlace.BOTTOM, 2.50);
        // FishBase: mature at 6.8 cm; the place near the shore and the age are estimates.
        estimated(broods, "lake_tanganyika_sardine", SpawningPlace.OPEN_WATER, 0.50);
        // The larvae drift in the open lake; the age is an estimate.
        estimated(broods, "lake_malawi_sardine", SpawningPlace.OPEN_WATER, 0.50);
        // The place and the age are estimates from related tetras.
        estimated(broods, "banded_tetra", SpawningPlace.PLANTS, 0.80);
        // Bears live young, which hide among plants. FishBase: mature after 8 to 12 months.
        guessed(broods, "green_swordtail", SpawningPlace.PLANTS, 0.80);
        // Bears live young, so there is no place of eggs to tell; the age is an estimate.
        guessed(broods, "pacific_four_eyed_fish", SpawningPlace.PLANTS, 0.80);
        // FishBase: 100 to 500 eggs on stones, wood or in a shallow pit, guarded by both parents; the age is an estimate.
        estimated(broods, "firemouth_cichlid", SpawningPlace.ROCK, 1.00);
        // Lays its eggs in small caves, and both parents guard the young; the age is an estimate.
        estimated(broods, "convict_cichlid", SpawningPlace.ROCK, 0.70);
        // Lays its eggs in caves among rocks, and both parents guard the young; the age is an estimate.
        estimated(broods, "midas_cichlid", SpawningPlace.ROCK, 1.50);
        // FishBase: up to 5,000 eggs on rocks, guarded by both parents; the age is an estimate.
        estimated(broods, "jaguar_cichlid", SpawningPlace.ROCK, 1.50);
        // Spawns among flooded plants, as gars do; the age is an estimate.
        estimated(broods, "tropical_gar", SpawningPlace.PLANTS, 3.00);
        // FishBase: spawns in nests on sandy ground; the age is an estimate.
        estimated(broods, "machaca", SpawningPlace.BOTTOM, 2.50);
        // Buries its eggs near the edge of the water; the age is an estimate.
        estimated(broods, "central_american_river_turtle", SpawningPlace.LAND, 10.00);
        // Bears live young, so there is no place of eggs to tell; the age is an estimate.
        guessed(broods, "mexican_blind_brotula", SpawningPlace.ROCK, 1.00);
        // FishBase: up to 600 eggs; that they lie on rock and the age are estimates from related species.
        estimated(broods, "cuban_cichlid", SpawningPlace.ROCK, 1.00);
        // Guards its eggs under stones; the larvae drift to the sea and come back up the streams. The age is an estimate.
        estimated(broods, "sirajo_goby", SpawningPlace.ROCK, 1.00);
        // Bears live young, which hide among plants. FishBase: 24 to 30 days until birth; the age is an estimate.
        guessed(broods, "southern_platyfish", SpawningPlace.PLANTS, 0.30);
        // FishBase: 1,000 to 1,500 eggs, mature at 15 months; that they lie on rock is an estimate.
        estimated(broods, "wolf_cichlid", SpawningPlace.ROCK, 1.25);
        // Spawns among flooded plants, as gars do; the age is an estimate.
        estimated(broods, "cuban_gar", SpawningPlace.PLANTS, 6.00);
        // The place and the age are estimates from related catfish.
        estimated(broods, "filespine_chulin", SpawningPlace.BOTTOM, 2.00);
        // Sheds its eggs into the water, as drums do; the age is an estimate.
        estimated(broods, "corvina_drum", SpawningPlace.OPEN_WATER, 4.00);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "argentine_hake", SpawningPlace.OPEN_WATER, 3.00);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "fuegian_sprat", SpawningPlace.OPEN_WATER, 1.50);
        // Lays large egg cases on sand and mud; the age is an estimate.
        estimated(broods, "plownose_chimaera", SpawningPlace.BOTTOM, 5.00);
        // Glues its eggs to rock, as clingfish do; the age is an estimate.
        estimated(broods, "chilean_clingfish", SpawningPlace.ROCK, 2.00);
        // Bears live young, so there is no place to tell; the age is an estimate.
        guessed(broods, "commersons_dolphin", SpawningPlace.OPEN_WATER, 7.00);
        // The female carries her eggs for most of a year; the age is an estimate.
        estimated(broods, "southern_king_crab", SpawningPlace.BOTTOM, 6.00);
        // Mature at about seven years; the female carries her eggs under her tail.
        published(broods, "juan_fernandez_lobster", SpawningPlace.ROCK, 7.00);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "red_cusk_eel", SpawningPlace.OPEN_WATER, 5.00);
        // Mature at about four years; glues egg capsules to rock.
        published(broods, "chilean_abalone", SpawningPlace.ROCK, 4.00);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "patagonian_blennie", SpawningPlace.OPEN_WATER, 4.50);
        // Ties its egg cases to seaweed; the age is an estimate.
        estimated(broods, "redspotted_catshark", SpawningPlace.PLANTS, 6.00);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "helianthus_sun_star", SpawningPlace.OPEN_WATER, 3.00);
        // The place and the age are estimates.
        estimated(broods, "glass_catfish", SpawningPlace.PLANTS, 1.00);
        // The place and the age are estimates.
        estimated(broods, "red_tailed_black_shark", SpawningPlace.ROCK, 1.50);
        // Glues its eggs to floating plants, as seen in aquariums; the age is an estimate.
        estimated(broods, "fire_eel", SpawningPlace.PLANTS, 2.00);
        // Lays its eggs in small pits in gravel, as seen in aquariums; the age is an estimate.
        estimated(broods, "reticulated_hillstream_loach", SpawningPlace.BOTTOM, 1.00);
        // Nothing is published; the place and the age are estimates.
        estimated(broods, "waterfall_climbing_cave_fish", SpawningPlace.BOTTOM, 1.00);
        // Bears live young in the water, so there is no place to tell; the age is an estimate.
        guessed(broods, "lake_taal_snake", SpawningPlace.OPEN_WATER, 2.50);
        // Scatters its eggs among plants, as seen in aquariums; the age is an estimate.
        estimated(broods, "sawbwa_barb", SpawningPlace.PLANTS, 0.50);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "freshwater_sardinella", SpawningPlace.OPEN_WATER, 0.60);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "siamese_tigerfish", SpawningPlace.OPEN_WATER, 3.00);
        // Its eggs float up among plants; the age is an estimate.
        estimated(broods, "kissing_gourami", SpawningPlace.PLANTS, 1.00);
        // Scatters its eggs in the open river; the age is an estimate.
        estimated(broods, "tinfoil_barb", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: eggs stick to the ground, where the male guards them; the age is an estimate.
        estimated(broods, "maldive_anemonefish", SpawningPlace.ROCK, 2.00);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "yellowback_fusilier", SpawningPlace.OPEN_WATER, 2.00);
        // FishBase: spawns in pairs; that the eggs drift and the age are estimates.
        estimated(broods, "queen_coris", SpawningPlace.OPEN_WATER, 3.00);
        // Bears live young, so there is no place to tell; the age is an estimate.
        guessed(broods, "indian_ocean_humpback_dolphin", SpawningPlace.OPEN_WATER, 10.00);
        // FishBase: one egg case per oviduct; that it lies among plants and the age are estimates.
        estimated(broods, "puffadder_shyshark", SpawningPlace.PLANTS, 7.00);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "roman_seabream", SpawningPlace.OPEN_WATER, 3.00);
        // Mature at about seven years, slowly for a seabream; sheds its eggs into the water.
        published(broods, "red_steenbras", SpawningPlace.OPEN_WATER, 7.00);
        // Sheds its eggs into the water; the age is an estimate.
        estimated(broods, "gem_tang", SpawningPlace.OPEN_WATER, 3.00);
        // Lays egg cases; the ground it lays them on and the age are estimates.
        estimated(broods, "short_tail_nurse_shark", SpawningPlace.BOTTOM, 8.00);
        // The male bears the young live; the age is an estimate.
        estimated(broods, "knysna_seahorse", SpawningPlace.OPEN_WATER, 0.80);
        // FishBase: one egg case per oviduct; that it lies among plants and the age are estimates.
        estimated(broods, "pyjama_shark", SpawningPlace.PLANTS, 8.00);
        return Map.copyOf(broods);
    }
}
