package com.wolffsmod.waterwildlife.dev;

import com.google.gson.Gson;
import com.mojang.logging.LogUtils;
import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.platform.TestPlayers;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import org.jetbrains.annotations.Nullable;
import org.slf4j.Logger;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.Holder;
import net.minecraft.core.QuartPos;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeMap;

/**
 * Counts what a diver sees in the waters of a usual world, on a server without a client: {@code tools/spawns.py} starts it and reads its
 * result. The rules in {@code ecology} can be tested alone, but how full a water looks also depends on the shape of real rivers and seas, on where
 * groups find a place to appear, and on where the animals swim then.
 */
public final class SpawnBenchmark
{
    private static final Logger LOGGER = LogUtils.getLogger();
    /** The file for the result. Without it, nothing here ever runs. */
    @Nullable
    private static final String RESULT = System.getProperty("waterwildlife.spawnBenchmark");
    private static final int PER_ROUND = 13;
    /** So far apart that no diver sees the animals of another. */
    private static final int APART = 700;
    private static final int SEARCHED = 9000;
    private static final int CHUNKS_AROUND = 6;
    /** The waters have filled by then, and the first groups have spread. */
    private static final int SETTLING_TICKS = 300;
    private static final int SAMPLES = 5;
    private static final int TICKS_PER_SAMPLE = 40;
    /** After that the diver swims on, for most of them do not stay where they are. */
    private static final int SWIMMING_SAMPLES = 5;
    private static final double SWIMMING_SPEED = 0.2;
    private static final int[] DISTANCES = {16, 32, 48};
    private static final int MOST_ROUND_TICKS = 6000;
    /** Fewer fish together are no school to a diver. */
    private static final int SCHOOL = 6;
    private static final int LARGE_SCHOOL = 15;

    /** A lake is at least so deep in the middle, and so wide. */
    private static final int LAKE_DEPTH = 4;
    private static final int TO_THE_SHORE = 12;
    private static final int TO_OTHER_WATERS = 40;

    /** What is looked for: a name and the biomes that belong to it. No biome tells where a lake is, so the ground has to. */
    private record Wanted(String name, List<String> biomes, List<String> beside, boolean isLake)
    {
        private Wanted(String name, List<String> biomes, List<String> beside)
        {
            this(name, biomes, beside, false);
        }

        private static Wanted lake(String name, String... biomes)
        {
            return new Wanted(name, List.of(biomes), List.of(), true);
        }
    }

    private static final List<Wanted> WANTED = List.of(new Wanted("river, cold", List.of("river"), List.of("taiga", "snowy_taiga", "old_growth_spruce_taiga", "old_growth_pine_taiga")),
        new Wanted("river, temperate", List.of("river"), List.of("plains", "forest", "birch_forest", "meadow", "dark_forest")),
        new Wanted("river, hot", List.of("river"), List.of("jungle", "sparse_jungle", "savanna", "desert", "bamboo_jungle")), new Wanted("swamp", List.of("swamp", "mangrove_swamp"), List.of()),
        new Wanted("coast", List.of("ocean", "lukewarm_ocean", "cold_ocean", "warm_ocean"), List.of("beach")), new Wanted("sea, cold", List.of("cold_ocean", "frozen_ocean"), List.of()),
        new Wanted("sea, temperate", List.of("ocean"), List.of()), new Wanted("sea, lukewarm", List.of("lukewarm_ocean"), List.of()), new Wanted("sea, warm", List.of("warm_ocean"), List.of()),
        new Wanted("deep sea", List.of("deep_ocean", "deep_lukewarm_ocean", "deep_cold_ocean"), List.of()),
        // Last, so that the places of the others stay the same. Not in snow, where lakes are frozen over and no diver gets in.
        Wanted.lake("lake, cold", "taiga", "old_growth_spruce_taiga", "old_growth_pine_taiga"),
        Wanted.lake("lake, temperate", "plains", "sunflower_plains", "forest", "flower_forest", "birch_forest", "dark_forest"),
        Wanted.lake("lake, hot", "jungle", "sparse_jungle", "bamboo_jungle", "savanna", "desert"));

    private static final List<String> OTHER_WATERS = List.of("river", "frozen_river", "beach", "snowy_beach", "stony_shore", "swamp", "mangrove_swamp", "ocean", "cold_ocean", "lukewarm_ocean",
        "warm_ocean", "frozen_ocean", "deep_ocean", "deep_cold_ocean", "deep_lukewarm_ocean", "deep_frozen_ocean");

    private record Site(Wanted wanted, BlockPos pos)
    {}

    private static final class Diver
    {
        private final Site site;
        private final ServerPlayer player;
        private final Map<String, Object> result = new LinkedHashMap<>();
        private final Map<String, Double> seen = new TreeMap<>();
        private final Map<String, Double> seenSwimming = new TreeMap<>();
        private final Set<String> species = new HashSet<>();
        private List<Map<String, Object>> schools = List.of();
        private float course;
        private boolean isInWater;

        private Diver(Site site, ServerPlayer player)
        {
            this.site = site;
            this.player = player;
        }
    }

    private static List<List<Site>> rounds;
    private static final List<Diver> DIVERS = new ArrayList<>();
    private static final List<Map<String, Object>> RESULTS = new ArrayList<>();
    private static int round = -1;
    private static int ticks;
    private static int waited;
    private static long nanos;

    private SpawnBenchmark()
    {}

    /** Called after every tick of every level. */
    public static void tick(ServerLevel level)
    {
        if (RESULT == null || level.dimension() != Level.OVERWORLD)
            return;
        try
        {
            advance(level);
        }
        catch (IOException | RuntimeException failure)
        {
            LOGGER.error("The spawn benchmark failed", failure);
            level.getServer().halt(false);
        }
    }

    private static void advance(ServerLevel level) throws IOException
    {
        if (rounds == null)
        {
            for (String command : List.of("gamerule doDaylightCycle false", "gamerule doWeatherCycle false", "time set 6000", "difficulty peaceful", "gamerule randomTickSpeed 0",
                // Only on 1.21. Elsewhere it takes as long as the time in the game.
                "tick sprint 1000000"))
                level.getServer().getCommands().performPrefixedCommand(level.getServer().createCommandSourceStack(), command);
            rounds = sites(level);
        }
        if (DIVERS.isEmpty())
        {
            if (++round >= rounds.size())
            {
                Files.writeString(Path.of(RESULT), new Gson().toJson(RESULTS));
                level.getServer().halt(false);
                return;
            }
            ticks = 0;
            waited = 0;
            for (Site site : rounds.get(round))
            {
                ServerPlayer player = TestPlayers.joinInSurvival(level);
                player.setNoGravity(true);
                player.setInvulnerable(true);
                moveTo(level, player, Vec3.atCenterOf(site.pos));
                DIVERS.add(new Diver(site, player));
            }
            return;
        }
        if (ticks == 0)
        {
            if (++waited < MOST_ROUND_TICKS && !DIVERS.stream().allMatch(diver -> isLoaded(level, diver.site.pos)))
                return;
            nanos = System.nanoTime();
            DIVERS.forEach(diver -> dive(level, diver));
        }
        ticks++;
        int swimming = SETTLING_TICKS + SAMPLES * TICKS_PER_SAMPLE;
        if (ticks > swimming)
            DIVERS.forEach(diver -> swimOn(level, diver));
        if (ticks > SETTLING_TICKS && (ticks - SETTLING_TICKS) % TICKS_PER_SAMPLE == 0)
            DIVERS.forEach(diver -> look(level, diver, ticks <= swimming ? diver.seen : diver.seenSwimming, ticks <= swimming ? SAMPLES : SWIMMING_SAMPLES));
        if (ticks == swimming)
            DIVERS.forEach(diver -> report(level, diver));
        if (ticks < swimming + SWIMMING_SAMPLES * TICKS_PER_SAMPLE)
            return;
        double millis = (System.nanoTime() - nanos) / 1.0e6 / ticks;
        LOGGER.info("Round {} of {}: {} ms per tick, waited {} ticks for the land", round + 1, rounds.size(), String.format("%.1f", millis), waited);
        for (Diver diver : DIVERS)
        {
            diver.result.put("seen", diver.seen);
            diver.result.put("seenSwimming", diver.seenSwimming);
            diver.result.put("seenSpecies", diver.species);
            diver.result.put("schools", diver.schools);
            diver.result.put("millisPerTick", millis);
            if (diver.isInWater)
                RESULTS.add(diver.result);
            level.getServer().getPlayerList().remove(diver.player);
        }
        DIVERS.clear();
        // They would else be there still when the next diver comes, for nobody is near to send them away.
        List<WildAnimal> left = new ArrayList<>();
        level.getAllEntities().forEach(entity ->
        {
            if (entity instanceof WildAnimal animal)
                left.add(animal);
        });
        left.forEach(WildAnimal::discard);
    }

    /** Each kind of water as often as the others, at places that the seed of the world decides. */
    private static List<List<Site>> sites(ServerLevel level)
    {
        int count = Integer.getInteger("waterwildlife.spawnBenchmark.sites", 1);
        Random random = new Random(level.getSeed());
        List<Site> found = new ArrayList<>();
        for (Wanted wanted : WANTED)
        {
            int left = count;
            for (int i = 0; i < 40000 && left > 0; i++)
            {
                BlockPos pos = new BlockPos(random.nextInt(2 * SEARCHED) - SEARCHED, level.getSeaLevel() - 1, random.nextInt(2 * SEARCHED) - SEARCHED);
                if (!is(level, pos, wanted.biomes) || !isBeside(level, pos, wanted.beside) || wanted.isLake && !isLake(level, pos) || found.stream().anyMatch(site -> site.pos.closerThan(pos, APART)))
                    continue;
                found.add(new Site(wanted, pos));
                left--;
            }
            if (left > 0)
                LOGGER.warn("{} places are missing for {}", left, wanted.name);
        }
        Collections.shuffle(found, random);
        List<List<Site>> all = new ArrayList<>();
        for (int i = 0; i < found.size(); i += PER_ROUND)
            all.add(found.subList(i, Math.min(found.size(), i + PER_ROUND)));
        return all;
    }

    private static boolean isBeside(ServerLevel level, BlockPos pos, List<String> biomes)
    {
        return biomes.isEmpty() || is(level, pos.east(32), biomes) || is(level, pos.west(32), biomes) || is(level, pos.north(32), biomes) || is(level, pos.south(32), biomes);
    }

    /** Whether the land will lie below the level of the sea here, with no river or sea near it. The world generator knows that without making the land. */
    private static boolean isLake(ServerLevel level, BlockPos pos)
    {
        // A hollow without water ends below the level of the sea.
        if (height(level, pos, Heightmap.Types.WORLD_SURFACE_WG) != level.getSeaLevel() || height(level, pos, Heightmap.Types.OCEAN_FLOOR_WG) > level.getSeaLevel() - LAKE_DEPTH)
            return false;
        int wet = 0;
        for (Direction side : Direction.Plane.HORIZONTAL)
        {
            if (isBeside(level, pos.relative(side, TO_OTHER_WATERS - 32), OTHER_WATERS))
                return false;
            if (height(level, pos.relative(side, TO_THE_SHORE), Heightmap.Types.OCEAN_FLOOR_WG) < level.getSeaLevel() - 1)
                wet++;
        }
        return wet >= 3;
    }

    private static int height(ServerLevel level, BlockPos pos, Heightmap.Types type)
    {
        return level.getChunkSource().getGenerator().getBaseHeight(pos.getX(), pos.getZ(), type, level, level.getChunkSource().randomState());
    }

    private static boolean is(ServerLevel level, BlockPos pos, List<String> biomes)
    {
        Holder<Biome> biome = level.getUncachedNoiseBiome(QuartPos.fromBlock(pos.getX()), QuartPos.fromBlock(level.getMaxBuildHeight() - 1), QuartPos.fromBlock(pos.getZ()));
        return biome.unwrapKey().map(key -> key.location()).filter(name -> name.getNamespace().equals(ResourceLocation.DEFAULT_NAMESPACE) && biomes.contains(name.getPath())).isPresent();
    }

    private static boolean isLoaded(ServerLevel level, BlockPos pos)
    {
        for (int x = -CHUNKS_AROUND; x <= CHUNKS_AROUND; x++)
            for (int z = -CHUNKS_AROUND; z <= CHUNKS_AROUND; z++)
                if (level.getChunkSource().getChunkNow((pos.getX() >> 4) + x, (pos.getZ() >> 4) + z) == null)
                    return false;
        return level.isPositionEntityTicking(pos);
    }

    /** Into the deepest water close by, two blocks below the surface or halfway to the bottom. */
    private static void dive(ServerLevel level, Diver diver)
    {
        BlockPos best = null;
        int deepest = 1;
        for (int x = -24; x <= 24; x += 4)
        {
            for (int z = -24; z <= 24; z += 4)
            {
                int depth = depth(level, diver.site.pos.getX() + x, diver.site.pos.getZ() + z);
                if (Math.min(depth, 12) <= deepest)
                    continue;
                deepest = Math.min(depth, 12);
                best = new BlockPos(diver.site.pos.getX() + x, level.getSeaLevel() - 1, diver.site.pos.getZ() + z);
            }
        }
        diver.isInWater = best != null;
        if (best != null)
            moveTo(level, diver.player, Vec3.atCenterOf(best).add(0.0, -Math.min(4.0, deepest * 0.5) - 1.0, 0.0));
    }

    /** At sea level, 0 without water. */
    private static int depth(ServerLevel level, int x, int z)
    {
        BlockPos surface = new BlockPos(x, level.getSeaLevel() - 1, z);
        if (level.getChunkSource().getChunkNow(x >> 4, z >> 4) == null || !level.getFluidState(surface).is(FluidTags.WATER))
            return 0;
        return surface.getY() + 1 - level.getHeight(Heightmap.Types.OCEAN_FLOOR, x, z);
    }

    /** Straight ahead, and round the bend where the water ends. */
    private static void swimOn(ServerLevel level, Diver diver)
    {
        if (!diver.isInWater)
            return;
        for (int turn = 0; turn < 12; turn++)
        {
            float course = diver.course + (turn % 2 == 0 ? 1 : -1) * (turn + 1) / 2 * 30.0F;
            Vec3 step = Vec3.directionFromRotation(0.0F, course);
            Vec3 ahead = diver.player.position().add(step.scale(3.0));
            if (depth(level, (int) Math.floor(ahead.x), (int) Math.floor(ahead.z)) < 2)
                continue;
            diver.course = course;
            moveTo(level, diver.player, diver.player.position().add(step.scale(SWIMMING_SPEED)));
            return;
        }
    }

    private static void moveTo(ServerLevel level, ServerPlayer player, Vec3 place)
    {
        player.setPos(place.x, place.y, place.z);
        // Usually the client's answer does this.
        level.getChunkSource().move(player);
    }

    private static void look(ServerLevel level, Diver diver, Map<String, Double> seen, int samples)
    {
        Vec3 eyes = diver.player.getEyePosition();
        Map<WildFish, Integer> visibleSchools = new LinkedHashMap<>();
        // Animals at an event come on top of what a water usually holds.
        for (WildAnimal animal : level.getEntitiesOfClass(WildAnimal.class, new AABB(eyes, eyes).inflate(96.0), animal -> animal.isSettled() && animal.attendance() == null))
        {
            double distance = animal.position().distanceTo(eyes);
            String guild = animal.species().habitat().guild().id();
            seen.merge("around/" + guild, 1.0 / samples, Double::sum);
            boolean visible = distance < 32.0
                && level.clip(new ClipContext(eyes, animal.position().add(0.0, animal.getBbHeight() * 0.5, 0.0), ClipContext.Block.VISUAL, ClipContext.Fluid.NONE, diver.player))
                    .getType() == HitResult.Type.MISS;
            if (visible)
            {
                seen.merge("visible/" + guild, 1.0 / samples, Double::sum);
                diver.species.add(animal.species().id());
                if (animal instanceof WildFish fish)
                    visibleSchools.merge(fish.leader() == null ? fish : fish.leader(), 1, Integer::sum);
            }
            for (int within : DISTANCES)
                if (distance < within)
                    seen.merge(within + "/" + guild, 1.0 / samples, Double::sum);
        }
        // Of each school only the part in sight counts.
        visibleSchools.values().removeIf(size -> size < SCHOOL);
        seen.merge("schools/any", (double) visibleSchools.size() / samples, Double::sum);
        seen.merge("schools/large", (double) visibleSchools.values().stream().filter(size -> size >= LARGE_SCHOOL).count() / samples, Double::sum);
        seen.merge("schools/largest", (double) visibleSchools.values().stream().mapToInt(size -> size).max().orElse(0) / samples, Double::sum);
        seen.merge("schools/none", (visibleSchools.isEmpty() ? 1.0 : 0.0) / samples, Double::sum);
        diver.schools = visibleSchools.entrySet().stream().map(school -> Map.<String, Object>of("species", school.getKey().species().id(), "visible", school.getValue(), "size",
            school.getKey().shoalSize(), "most", school.getKey().biology().maxShoal())).toList();
    }

    private static void report(ServerLevel level, Diver diver)
    {
        WildlifeSpawner.Report report = WildlifeSpawner.of(level).report(level, diver.player);
        diver.result.put("water", diver.site.wanted.name);
        diver.result.put("place", diver.player.blockPosition().toShortString());
        Map<String, Double> areas = new TreeMap<>();
        for (WaterKind kind : WaterKind.values())
            areas.put(kind.id(), report.areas().getOrDefault(kind, 0.0));
        diver.result.put("areas", areas);
        diver.result.put("realms", report.realms().toString());
        diver.result.put("community", report.community());
        diver.result.put("belongs", report.belongs());
        diver.result.put("limits", report.limits());
        diver.result.put("counts", report.counts());
        diver.result.put("spawnerMicros", report.averageMicros());
        Map<String, Integer> limits = new TreeMap<>();
        for (Guild guild : Guild.values())
            limits.put(guild.id(), guild.usualLimit());
        diver.result.put("usualLimits", limits);
    }
}
