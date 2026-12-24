package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.ecology.Guild;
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
    private static final Map<Guild, ForgeConfigSpec.IntValue> MAX_PER_PLAYER = new EnumMap<>(Guild.class);
    private static final ForgeConfigSpec.ConfigValue<List<? extends String>> ADDITIONAL_DIMENSIONS;
    private static final ForgeConfigSpec.BooleanValue NATIVE_REGIONS;
    private static final ForgeConfigSpec.IntValue NATIVE_REGION_SIZE;

    private static final ForgeConfigSpec.BooleanValue POPULATIONS_ENABLED;
    private static final ForgeConfigSpec.IntValue FISH_PER_VISIBLE_FISH;
    private static final ForgeConfigSpec.DoubleValue LOWEST_LEVEL;
    private static final ForgeConfigSpec.DoubleValue RECOVERY_SPEED;
    private static final ForgeConfigSpec.BooleanValue COUNT_ALL_DEATHS;
    private static final ForgeConfigSpec.BooleanValue FEWER_BITES;
    private static final ForgeConfigSpec.DoubleValue PREDATOR_INFLUENCE;
    private static final ForgeConfigSpec.BooleanValue SHOW_HINT;
    private static final ForgeConfigSpec.BooleanValue SPECIES_CAN_DIE_OUT;

    private static final ForgeConfigSpec.BooleanValue ANIMALS_BITE;
    private static final ForgeConfigSpec.DoubleValue BITE_STRENGTH;

    private static final ForgeConfigSpec.BooleanValue SHOW_REGION;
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
        ADDITIONAL_DIMENSIONS = builder
            .comment("Dimensions besides the Overworld where animals of this mod settle and bite, such as [\"twilightforest:twilight_forest\"].",
                "Only for waters under an open sky, and where the climate suits them. Buckets and spawn eggs work in every dimension.")
            .defineListAllowEmpty(List.of("additionalDimensions"), List::of, name -> name instanceof String text && ResourceLocation.tryParse(text) != null);
        NATIVE_REGIONS = builder.comment("Let each water have fish of one part of the real world only, such as Europe or North America, so that another lake far away has others.",
            "If false, species from all over the world live together wherever water and climate suit them.").define("nativeRegions", true);
        NATIVE_REGION_SIZE = builder
            .comment("How large the areas are that share a part of the real world, in blocks on average. Swamps, seas, and rivers with lakes each have their own in every area.",
                "Changing it changes which fish live where, in existing worlds too.")
            .defineInRange("nativeRegionSize", 1500, 512, 100000);
        builder.comment("Most animals of each group that settle around one player by themselves, in an area of about 192 by 192 blocks.",
            "Lower numbers save server time and make waters emptier, but not poorer in species, unless a group has fewer places than species. 0 turns a group off.",
            "drifter: jellyfish. giant: whales and other animals from about 5 m on. shark: large sharks. predator: fish that hunt alone, such as pike.").push("maxPerPlayer");
        for (Guild guild : Guild.values())
            MAX_PER_PLAYER.put(guild, builder.defineInRange(guild.id(), guild.usualLimit(), 0, 400));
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
        builder.comment("No animal of this mod goes after players. Some bite once when they are hurt, cornered or pressed on in spite of a warning.").push("defence");
        ANIMALS_BITE = builder.comment("If false, they only warn and flee. On Peaceful they never bite.").define("animalsBite", true);
        BITE_STRENGTH = builder.comment("How strong bites are: 2 is twice as strong. At 1 a shark of 130 kg takes four hearts of a player without armour, and most others far less.")
            .defineInRange("biteStrength", 1.0, 0.0, 10.0);
        builder.pop();
        builder.push("fieldGuide");
        SHOW_REGION = builder.comment("Tell a player who holds the field guide which part of the real world the nearest water belongs to, when taking it in hand and when that changes.",
            "The first page of the guide shows it in any case.").define("showRegion", true);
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

    /** The most animals of a guild that settle around one player. */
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
