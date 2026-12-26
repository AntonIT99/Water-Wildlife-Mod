package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.SettledArea;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.world.VanillaAquatic;
import net.minecraftforge.common.ForgeConfigSpec;

import net.minecraft.resources.ResourceLocation;

import java.util.EnumMap;
import java.util.List;
import java.util.Map;

/** The common config, waterwildlife-common.toml. Keep names, defaults and comments equal in both versions. */
public final class WildlifeConfig
{
    static final ForgeConfigSpec SPEC;

    static final ForgeConfigSpec.BooleanValue DISABLE_ALL_OTHER_AQUATIC_SPAWNS;
    static final Map<VanillaAquatic, ForgeConfigSpec.BooleanValue> DISABLE_VANILLA = new EnumMap<>(VanillaAquatic.class);
    private static final ForgeConfigSpec.IntValue AREA_SIZE;
    private static final Map<Guild, ForgeConfigSpec.IntValue> MAX_PER_PLAYER = new EnumMap<>(Guild.class);
    private static final ForgeConfigSpec.ConfigValue<List<? extends String>> ADDITIONAL_DIMENSIONS;
    private static final ForgeConfigSpec.BooleanValue NATIVE_REGIONS;
    private static final ForgeConfigSpec.IntValue NATIVE_REGION_SIZE;
    private static final ForgeConfigSpec.BooleanValue REGIONS_FOLLOW_LANDSCAPE;
    private static final ForgeConfigSpec.DoubleValue OUTSIDE_SALMON_RUNS;
    private static final ForgeConfigSpec.DoubleValue SHOAL_SIZE;
    private static final ForgeConfigSpec.BooleanValue CHANGING_ABUNDANCE;

    private static final ForgeConfigSpec.BooleanValue POPULATIONS_ENABLED;
    private static final ForgeConfigSpec.IntValue FISH_PER_VISIBLE_FISH;
    private static final ForgeConfigSpec.DoubleValue LOWEST_LEVEL;
    private static final ForgeConfigSpec.DoubleValue RECOVERY_SPEED;
    private static final ForgeConfigSpec.BooleanValue COUNT_ALL_DEATHS;
    private static final ForgeConfigSpec.BooleanValue FEWER_BITES;
    private static final ForgeConfigSpec.DoubleValue PREDATOR_INFLUENCE;
    private static final ForgeConfigSpec.BooleanValue SHOW_HINT;
    private static final ForgeConfigSpec.BooleanValue SPECIES_CAN_DIE_OUT;

    private static final Map<WaterEvent, ForgeConfigSpec.DoubleValue> EVENTS = new EnumMap<>(WaterEvent.class);
    private static final ForgeConfigSpec.DoubleValue AFTER_RAIN;

    private static final ForgeConfigSpec.BooleanValue ANIMALS_BITE;
    private static final ForgeConfigSpec.DoubleValue BITE_STRENGTH;
    private static final ForgeConfigSpec.DoubleValue URCHIN_SPINES;

    private static final ForgeConfigSpec.BooleanValue ANIMALS_HOLD_ON;
    private static final ForgeConfigSpec.BooleanValue ANIMALS_ESCORT;
    private static final ForgeConfigSpec.DoubleValue HOST_HARM;
    private static final ForgeConfigSpec.IntValue MOST_PER_ANIMAL;
    private static final ForgeConfigSpec.BooleanValue ANIMALS_EAT_STARFISH;

    private static final ForgeConfigSpec.BooleanValue SHOW_REGION;
    private static final ForgeConfigSpec.BooleanValue REVEAL_ALL_SPECIES;
    private static final ForgeConfigSpec.BooleanValue CALM_TANKS;
    private static final ForgeConfigSpec.IntValue LARGEST_TANK;
    private static final ForgeConfigSpec.BooleanValue BREEDING;
    private static final ForgeConfigSpec.DoubleValue BREEDING_INTERVAL;
    private static final ForgeConfigSpec.IntValue BROOD_SIZE;
    private static final ForgeConfigSpec.IntValue MAX_FISH_PER_TANK;
    private static final ForgeConfigSpec.DoubleValue SPACE_PER_FISH;
    private static final ForgeConfigSpec.BooleanValue BREEDING_NEEDS_WARMTH;
    private static final ForgeConfigSpec.BooleanValue BREEDING_NEEDS_PLACE;
    private static final ForgeConfigSpec.BooleanValue BREEDING_NEEDS_FOOD;
    private static final ForgeConfigSpec.DoubleValue GROWTH_SPEED;
    private static final ForgeConfigSpec.BooleanValue HUNTERS_EAT_KEPT_FISH;

    private static final ForgeConfigSpec.DoubleValue AIR_SUPPLY;
    private static final ForgeConfigSpec.DoubleValue DEPTH_INFLUENCE;
    private static final ForgeConfigSpec.DoubleValue SHYNESS_INFLUENCE;

    static
    {
        ForgeConfigSpec.Builder builder = new ForgeConfigSpec.Builder();
        builder.push("spawning");
        DISABLE_ALL_OTHER_AQUATIC_SPAWNS = builder
            .comment("Stop every aquatic mob that is not of this mod from spawning naturally in the Overworld, those of other mods included.",
                "That is all that spawns in water, so drowned and guardians too, and turtles. The options in disableVanilla then make no difference there.",
                "The rod then catches other fish only where no fish of this mod lives.", "Mobs already in the world, spawn eggs, buckets, spawners and commands are not affected.")
            .define("disableAllOtherAquaticSpawns", false);
        AREA_SIZE = builder
            .comment("How wide the area around each player is in which animals of this mod settle, in blocks. This is the full width: 192 means",
                "about 96 blocks from you in each direction. The area goes with you. Animals appear in it out of your sight, and those you",
                "leave behind are removed once they are outside it and no other player is near. If you come back, new ones settle there.",
                "Animals from buckets and spawn eggs, and those with a name, are never removed.", "",
                "The limits in maxPerPlayer are meant for a width of 192 and are adapted to any other, so that the water always looks equally full:", "  128: a bit less than half as many animals",
                "  192: exactly the numbers in maxPerPlayer", "  320: almost three times as many, which also costs the server almost three times as much",
                "Small fish and bottom dwellers cannot be seen from afar. They settle within 64 blocks of you, and a larger area has no more of them.",
                "You hardly see farther than the usual area under water, so a larger one is seldom worth it.", "",
                "Animals beyond the simulation distance of the server would stand still. If that is lower than half of this width, the area",
                "therefore shrinks to fit, and the limits with it. With a simulation distance of 5 chunks (80 blocks) it is 160 wide and holds",
                "about 70 % of the animals. If the simulation distance is raised again, the area grows back by itself, but never beyond this width.",
                "Very long animals such as whales are seen from afar, so they come and go farther out, up to 128 blocks from you.")
            .defineInRange("areaSize", SettledArea.USUAL_SIZE, SettledArea.SMALLEST_SIZE, SettledArea.LARGEST_SIZE);
        ADDITIONAL_DIMENSIONS = builder
            .comment("Dimensions besides the Overworld where animals of this mod settle and bite, such as [\"twilightforest:twilight_forest\"].",
                "Only for waters under an open sky, and where the climate suits them. Buckets and spawn eggs work in every dimension.")
            .defineListAllowEmpty(List.of("additionalDimensions"), List::of, name -> name instanceof String text && ResourceLocation.tryParse(text) != null);
        NATIVE_REGIONS = builder.comment("Let each water have fish of one part of the real world only, such as Europe or North America, so that another lake far away has others.",
            "If false, species from all over the world live together wherever water and climate suit them.").define("nativeRegions", true);
        NATIVE_REGION_SIZE = builder
            .comment("How large the areas are that share a part of the real world, in blocks on average. Swamps, seas, and rivers with lakes each have their own in every area.",
                "With regionsFollowLandscape, neighbouring areas can join, so many regions are larger than this.", "Changing it changes which fish live where, in existing worlds too.")
            .defineInRange("nativeRegionSize", 1200, 512, 100000);
        REGIONS_FOLLOW_LANDSCAPE = builder.comment("Let the regions end where cold, temperate and warm country meet if that is near, and let neighbouring areas of the same climate join,",
            "so that wide uniform country has large regions and varied country small ones. If false, their borders lie anywhere.", "Changing it changes which fish live where, in existing worlds too.")
            .define("regionsFollowLandscape", true);
        OUTSIDE_SALMON_RUNS = builder.comment("Salmon and a few others climb the rivers to spawn, for three days in each cycle of the moon: most between new moon and full moon,",
            "those that spawn in spring between full moon and new moon. This is the part of their usual number that is in rivers at other times.",
            "0 is none, and 1 turns the runs off, so that there are always equally many.").defineInRange("salmonOutsideRuns", 0.25, 0.0, 1.0);
        SHOAL_SIZE = builder.comment("How large shoals can grow. Most are small and a few are large: up to about 60 fish for herring and sardines, 30 to 40 for many others.",
            "2 allows twice as many, 0.5 half as many. Only their sizes change, not how many fish there are, which small_fish_nearby limits.").defineInRange("shoalSize", 1.0, 0.25, 3.0);
        CHANGING_ABUNDANCE = builder
            .comment("Let the number of small fish change from place to place and over the days, between 50 % and 100 % of small_fish_nearby.", "If false, it is 75 % everywhere and always.")
            .define("changingAbundance", true);
        builder.comment("The most animals of each group that settle around one player by themselves, if the area is 192 blocks wide (see areaSize).",
            "These are upper limits, not targets: how many really live in a water depends on its size. A pond has a few fish and never", "reaches them, a wide sea does.", "",
            "All species of a group share its number. With small_fish_nearby = 220, a sea with herring, mackerel and anchovy has at most 220 of them together,",
            "not 220 of each. The groups do not take places from each other. If there are more species than places, the rarest are missing.",
            "Players close together share the same animals, players far apart each have their own.", "",
            "Lower numbers save server time and make waters emptier. 0 turns a group off. What already swims there stays until you leave.", "",
            "  small_fish_nearby: small and medium fish, up to about 40 cm, such as roach, perch and herring, within 64 blocks",
            "  large_fish: larger fish, and hunters that live in schools, such as tuna", "  predator: fish that hunt others alone, such as pike",
            "  bottom_dweller_nearby: what lives on or in the ground, such as plaice, within 64 blocks", "  drifter: jellyfish and others that go with the current",
            "  giant: whales, whale sharks and other animals from about 5 m on", "  shark: large sharks").push("maxPerPlayer");
        for (Guild guild : Guild.values())
            MAX_PER_PLAYER.put(guild, builder.defineInRange(guild.limitId(), guild.usualLimit(), 0, 400));
        builder.pop();
        builder.comment("Stop single vanilla mobs from spawning naturally, in every dimension. The rod then catches such a fish only where no fish of this mod lives.",
            "Mobs already in the world, spawn eggs, buckets, spawners and commands are not affected.").push("disableVanilla");
        for (VanillaAquatic mob : VanillaAquatic.values())
            DISABLE_VANILLA.put(mob, builder.define(mob.id(), false));
        builder.pop();
        builder.pop();
        builder.comment("Waters remember how many animals players take, and recover over the following days.").push("populations");
        POPULATIONS_ENABLED = builder.comment("If false, whatever is caught is simply replaced.").define("enabled", true);
        FISH_PER_VISIBLE_FISH = builder.comment("How many animals live in a water for each one that swims there. The higher, the less a single catch matters.").defineInRange("fishPerVisibleFish", 10,
            1, 1000);
        LOWEST_LEVEL = builder.comment("Part of the usual number of a species that always remains, however many are caught.").defineInRange("lowestLevel", 0.25, 0.0, 1.0);
        RECOVERY_SPEED = builder.comment("How fast waters recover: 2 is twice as fast, 0 is never.").defineInRange("recoverySpeed", 1.0, 0.0, 100.0);
        COUNT_ALL_DEATHS = builder.comment("Also count what no player catches or kills: accidents, killing machines and fishing machines.", "An animal eaten by another of this mod never counts.")
            .define("countAllDeaths", false);
        FEWER_BITES = builder.comment("Let fish bite less often where few are left.").define("fewerBites", true);
        PREDATOR_INFLUENCE = builder.comment("How strongly predators and their prey affect each other's number: 2 is twice as strongly, 0 is not at all.").defineInRange("predatorInfluence", 1.0, 0.0,
            3.0);
        SHOW_HINT = builder.comment("Tell a player who fishes where less than half of the fish are left.").define("showHint", true);
        SPECIES_CAN_DIE_OUT = builder.comment("Let a species disappear for good from a region of 64 by 64 blocks once the last one is taken. lowestLevel then has no effect.")
            .define("speciesCanDieOut", false);
        builder.pop();
        builder.comment("Things that happen in some waters for a while. The seed of the world and the day decide where and when, so all players meet the same ones.",
            "They bring other animals rather than more: as long as they last, fewer small fish settle around you. 1 is as frequent as usual, 2 is twice as",
            "frequent, 0 is never. A change takes effect at once.", "", "  eelNights: eels go down the rivers in rainy nights around new moon. A higher number adds nights farther from new moon",
            "  spawningGatherings: many of one species, such as groupers, meet at one place from the night before full moon until the night after it",
            "  jellyfishBlooms: for four days, one stretch of sea is full of jellyfish", "  baitBalls: small fish pack into a dense ball by day, and tuna, dolphins or sharks feed on them",
            "  whaleFalls: a dead whale lies on the bottom of the deep sea for sixteen days and feeds crabs, hagfish and sharks",
            "  rareVisitors: a single animal strays from the seas next to its own").push("events");
        for (WaterEvent event : WaterEvent.values())
            EVENTS.put(event, builder.defineInRange(event.optionName(), 1.0, 0.0, 10.0));
        AFTER_RAIN = builder.comment("How much more active fresh waters are while it rains and for five minutes after it: hunters get hungry again sooner, and fish bite more readily.",
            "2 is twice as much, 0 is not at all.").defineInRange("afterRain", 1.0, 0.0, 3.0);
        builder.pop();
        builder.comment("No animal of this mod goes after players. Some bite once when they are hurt, cornered or pressed on in spite of a warning.").push("defence");
        ANIMALS_BITE = builder.comment("If false, they only warn and flee, and electric fish give no shocks to players. On Peaceful they never bite or shock.").define("animalsBite", true);
        BITE_STRENGTH = builder
            .comment("How strong bites and electric shocks are: 2 is twice as strong. At 1 a shark of 130 kg takes four hearts of a player without armour, and most others far less.")
            .defineInRange("biteStrength", 1.0, 0.0, 10.0);
        URCHIN_SPINES = builder.comment("What it costs to step on a sea urchin or hit it with a bare hand, in half hearts. Anything worn on the feet protects them. 0 makes urchins harmless.")
            .defineInRange("urchinSpines", 1.0, 0.0, 20.0);
        builder.pop();
        builder.comment("Sharksuckers ride on sharks, rays, turtles and whales, and lampreys suck the blood of larger fish. Neither touches players.").push("holdingOn");
        ANIMALS_HOLD_ON = builder.comment("If false, they only swim about.").define("enabled", true);
        HOST_HARM = builder.comment("What a lamprey's meal costs the fish, in half hearts. It never takes a fish below half of its health, and leaves kept ones alone.").defineInRange("lampreyHarm",
            1.0, 0.0, 20.0);
        MOST_PER_ANIMAL = builder.comment("How many hold on to one animal at the same time.").defineInRange("mostPerAnimal", 2, 1, 3);
        builder.pop();
        builder.comment("Pilot fish swim along with large sharks, rays and turtles, which leave them alone.").push("escorting");
        ANIMALS_ESCORT = builder.comment("If false, they only swim about in their shoals.").define("enabled", true);
        builder.pop();
        builder.push("feeding");
        ANIMALS_EAT_STARFISH = builder.comment("Let harlequin shrimps and Triton's trumpets feed on wild starfish of their reefs now and then. A large starfish dies only after several meals.")
            .define("animalsEatStarfish", true);
        builder.pop();
        builder.push("fieldGuide");
        SHOW_REGION = builder.comment("Tell a player who holds the field guide which part of the real world the nearest water belongs to, when taking it in hand and when that changes.",
            "The first page of the guide shows it in any case.").define("showRegion", true);
        REVEAL_ALL_SPECIES = builder.comment("Show every species in the field guide from the start. If false, each is a dark outline until the player has watched one.",
            "Discoveries, catches and advancements are recorded either way. /waterwildlife guide reveal on|off decides for single players.").define("revealAllSpecies", false);
        builder.pop();

        builder.comment("Animals that someone keeps: in tanks, ponds and everywhere else a player put them.").push("aquariums");
        CALM_TANKS = builder.comment("Let kept animals mind the walls of their tank, swim calmly and get used to people outside it.",
            "Kept are those from buckets, spawn eggs, commands and tanks. If false, they behave as in open water.").define("calmBehaviour", true);
        LARGEST_TANK = builder.comment("Waters of more blocks than this are no tanks: kept animals grow there but do not breed. A higher number costs more server time.").defineInRange("largestTank",
            4096, 1, 65536);
        BREEDING = builder.comment("Let kept animals breed in tanks.").define("breeding", true);
        BREEDING_INTERVAL = builder.comment("Days until a pair can breed again.").defineInRange("breedingInterval", 3.0, 0.0, 1000.0);
        BROOD_SIZE = builder.comment("Most young of one pair at a time.").defineInRange("broodSize", 6, 1, 64);
        MAX_FISH_PER_TANK = builder.comment("With this many animals in a tank none breed any more, however much room is left.").defineInRange("maxAnimalsPerTank", 40, 1, 1000);
        SPACE_PER_FISH = builder
            .comment("How much room each animal needs to grow and breed: 2 is twice as much, 0 is none.",
                "At 1 that is a cube five body lengths wide, such as 1 block for a roach or 16 blocks for a pike. In less room they stay healthy, but small.")
            .defineInRange("spacePerAnimal", 1.0, 0.0, 100.0);
        BREEDING_NEEDS_WARMTH = builder.comment("Let animals breed only where the climate suits them. Magma beside a tank warms it, ice cools it.").define("breedingNeedsWarmth", true);
        BREEDING_NEEDS_PLACE = builder.comment("Let animals breed only where they find what they spawn on, such as plants, gravel or stone.").define("breedingNeedsPlace", true);
        BREEDING_NEEDS_FOOD = builder.comment("Let animals breed only if they were fed lately. They never starve.").define("breedingNeedsFood", true);
        GROWTH_SPEED = builder.comment("How fast kept animals grow: 2 is twice as fast, 0 is never. At 1 the young are grown up after 2 to 10 days, depending on the species.",
            "Young then stay young, so leave breeding off with 0.").defineInRange("growthSpeed", 1.0, 0.0, 100.0);
        HUNTERS_EAT_KEPT_FISH = builder.comment("Let hunters eat kept animals too, whether they are kept themselves or not.").define("huntersEatKeptAnimals", false);
        builder.pop();
        builder.comment("Diving gear, and how close animals let someone in the water come.").push("diving");
        AIR_SUPPLY = builder.comment("How long the air in a tank lasts: 2 is twice as long, 0 is for ever. At 1 a full tank lasts 20 minutes for a calm swimmer near the surface.")
            .defineInRange("airSupply", 1.0, 0.0, 100.0);
        DEPTH_INFLUENCE = builder.comment("How much faster air is used up in the depth: 2 is twice as much, 0 is not at all. At 1 it lasts half as long at 10 blocks and a quarter at 30.")
            .defineInRange("depthInfluence", 1.0, 0.0, 10.0);
        SHYNESS_INFLUENCE = builder.comment("How much the distance at which animals flee depends on how fast a player swims, on the bubbles of a tank and on how much is fished there.",
            "2 is twice as much, 0 is not at all.").defineInRange("shynessInfluence", 1.0, 0.0, 2.0);
        builder.pop();
        SPEC = builder.build();
    }

    private WildlifeConfig()
    {}

    public static boolean disableAllOtherAquaticSpawns()
    {
        return DISABLE_ALL_OTHER_AQUATIC_SPAWNS.get();
    }

    public static boolean disablesVanilla(VanillaAquatic mob)
    {
        return DISABLE_VANILLA.get(mob).get();
    }

    /** The width in blocks of the area around a player in which animals settle. */
    public static int areaSize()
    {
        return AREA_SIZE.get();
    }

    /** The most animals of a guild that settle around one player, in an area of the usual size. */
    public static int maxPerPlayer(Guild guild)
    {
        return MAX_PER_PLAYER.get(guild).get();
    }

    public static List<? extends String> additionalDimensions()
    {
        return ADDITIONAL_DIMENSIONS.get();
    }

    public static boolean nativeRegions()
    {
        return NATIVE_REGIONS.get();
    }

    public static int nativeRegionSize()
    {
        return NATIVE_REGION_SIZE.get();
    }

    public static boolean regionsFollowLandscape()
    {
        return REGIONS_FOLLOW_LANDSCAPE.get();
    }

    /** How large shoals can grow, compared with the usual. */
    public static double shoalSize()
    {
        return SHOAL_SIZE.get();
    }

    /** Whether there are now more and now fewer small fish, see Plenty. */
    public static boolean changingAbundance()
    {
        return CHANGING_ABUNDANCE.get();
    }

    /** The part of those that climb rivers to spawn which is there outside their run. */
    public static double salmonOutsideRuns()
    {
        return OUTSIDE_SALMON_RUNS.get();
    }

    public static boolean populationsEnabled()
    {
        return POPULATIONS_ENABLED.get();
    }

    public static int fishPerVisibleFish()
    {
        return FISH_PER_VISIBLE_FISH.get();
    }

    public static double lowestLevel()
    {
        return LOWEST_LEVEL.get();
    }

    public static double recoverySpeed()
    {
        return RECOVERY_SPEED.get();
    }

    public static boolean countAllDeaths()
    {
        return COUNT_ALL_DEATHS.get();
    }

    public static boolean fewerBites()
    {
        return FEWER_BITES.get();
    }

    public static double predatorInfluence()
    {
        return PREDATOR_INFLUENCE.get();
    }

    public static boolean showHint()
    {
        return SHOW_HINT.get();
    }

    public static boolean speciesCanDieOut()
    {
        return SPECIES_CAN_DIE_OUT.get();
    }

    public static boolean animalsBite()
    {
        return ANIMALS_BITE.get();
    }

    public static double biteStrength()
    {
        return BITE_STRENGTH.get();
    }

    public static double urchinSpines()
    {
        return URCHIN_SPINES.get();
    }

    public static boolean animalsEscort()
    {
        return ANIMALS_ESCORT.get();
    }

    public static boolean animalsHoldOn()
    {
        return ANIMALS_HOLD_ON.get();
    }

    /** What a lamprey's meal costs its host, in half hearts. */
    public static double hostHarm()
    {
        return HOST_HARM.get();
    }

    public static int mostPerAnimal()
    {
        return MOST_PER_ANIMAL.get();
    }

    /** How frequent an event is: 1 is usual, 0 never. */
    public static double eventFrequency(WaterEvent event)
    {
        return EVENTS.get(event).get();
    }

    /** How much rain stirs the animals of fresh water: 1 is usual, 0 not at all. */
    public static double afterRain()
    {
        return AFTER_RAIN.get();
    }

    public static boolean animalsEatStarfish()
    {
        return ANIMALS_EAT_STARFISH.get();
    }

    public static boolean revealAllSpecies()
    {
        return REVEAL_ALL_SPECIES.get();
    }

    public static boolean showRegion()
    {
        return SHOW_REGION.get();
    }

    public static boolean calmTanks()
    {
        return CALM_TANKS.get();
    }

    public static int largestTank()
    {
        return LARGEST_TANK.get();
    }

    public static boolean breeding()
    {
        return BREEDING.get();
    }

    public static double breedingInterval()
    {
        return BREEDING_INTERVAL.get();
    }

    public static int broodSize()
    {
        return BROOD_SIZE.get();
    }

    public static int maxFishPerTank()
    {
        return MAX_FISH_PER_TANK.get();
    }

    public static double spacePerFish()
    {
        return SPACE_PER_FISH.get();
    }

    public static boolean breedingNeedsWarmth()
    {
        return BREEDING_NEEDS_WARMTH.get();
    }

    public static boolean breedingNeedsPlace()
    {
        return BREEDING_NEEDS_PLACE.get();
    }

    public static boolean breedingNeedsFood()
    {
        return BREEDING_NEEDS_FOOD.get();
    }

    public static double growthSpeed()
    {
        return GROWTH_SPEED.get();
    }

    public static boolean huntersEatKeptFish()
    {
        return HUNTERS_EAT_KEPT_FISH.get();
    }

    public static double airSupply()
    {
        return AIR_SUPPLY.get();
    }

    public static double depthInfluence()
    {
        return DEPTH_INFLUENCE.get();
    }

    public static double shynessInfluence()
    {
        return SHYNESS_INFLUENCE.get();
    }
}
