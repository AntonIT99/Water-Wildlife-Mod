package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.SwimLevel;
import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.ecology.Community;
import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.Landscape;
import com.wolffsmod.waterwildlife.ecology.Occasion;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.Realms;
import com.wolffsmod.waterwildlife.ecology.SettledArea;
import com.wolffsmod.waterwildlife.ecology.Shoals;
import com.wolffsmod.waterwildlife.ecology.Stock;
import com.wolffsmod.waterwildlife.ecology.WaterBody;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.ecology.WaterSurvey;
import com.wolffsmod.waterwildlife.ecology.Waters;
import com.wolffsmod.waterwildlife.entity.Attendance;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.ai.OpenWater;
import com.wolffsmod.waterwildlife.platform.NaturalSpawn;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.SpawnGroupData;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Comparator;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.WeakHashMap;
import java.util.function.Predicate;
import java.util.stream.Collectors;

/**
 * Settles waters around players with the species that belong there.
 *
 * <p>
 * It replaces vanilla's spawning for this mod's animals. Vanilla draws a species by biome alone and
 * gives all small fish one common limit, which the first shoal uses up. Here every region of water
 * has a {@link Stock} that follows from its size and its {@link Community}, less what players took from
 * it lately, and only the difference between that and what is there is ever added.
 */
public final class WildlifeSpawner
{
    private static final Map<ServerLevel, WildlifeSpawner> SPAWNERS = new WeakHashMap<>();

    public static final int INTERVAL = 10;
    /** How deep below the surface one is set down that lies on it. */
    private static final double AFLOAT = 0.05;
    /** Fish are drawn up to 40 blocks away, so beyond this nobody sees them appear. */
    private static final double OUT_OF_VIEW = 44.0;
    private static final double NEAREST = 24.0;
    /** Very long animals are seen from farther away, so they come and go farther off. */
    private static final double NEAREST_HUGE = 64.0;
    private static final double OUT_OF_VIEW_OF_HUGE = 76.0;
    private static final int COURSES_TRIED = 6;
    /** Someone who has just arrived finds the water alive, and is still looking at a loading screen. */
    private static final int ARRIVAL_TICKS = 100;
    private static final double NEAREST_ON_ARRIVAL = 10.0;
    private static final double ARRIVAL_DISTANCE = 48.0;
    private static final int PLACES_TRIED = 8;
    /** Most appear over ground they like, but not all: fish swim about. */
    private static final double OVER_LIKED_GROUND = 0.85;
    /** How often to look whether more of a lake or river has come into view. */
    private static final int LOOK_AROUND_TICKS = 60;
    private static final double NEARNESS_STEP = 32.0;
    /** Compared with all small fish of a region. An estimate. */
    private static final double SHARE_OF_LARGE_SHOAL = 1.3;
    /** How many leave at a time for those that come, about one shoal. */
    private static final int MOST_LEAVING = 10;
    private static final double TOLERATED_SURPLUS = 0.5;

    private final WaterSurveyor surveyor = new WaterSurveyor();
    private final Zones zones = new Zones();
    private final WaterEvents events = new WaterEvents();
    private final Map<Long, Region> regions = new HashMap<>();
    private final Map<UUID, Visit> visits = new HashMap<>();
    private double averageMicros;

    private record Visit(Vec3 position, long arrived)
    {}

    private WildlifeSpawner()
    {}

    public static WildlifeSpawner of(ServerLevel level)
    {
        return SPAWNERS.computeIfAbsent(level, key -> new WildlifeSpawner());
    }

    /** Called after every tick of every level. */
    public static void tick(ServerLevel level)
    {
        if (level.getGameTime() % INTERVAL == 0 && !level.players().isEmpty())
            of(level).run(level);
    }

    private void run(ServerLevel level)
    {
        long start = System.nanoTime();
        SettledArea area = area(level);
        Census census = takeCensus(level, area);
        this.events.tidy(level, census);
        AfterRain.tick(level, census.settled, INTERVAL);
        if (level.getGameRules().getBoolean(GameRules.RULE_DOMOBSPAWNING) && level.getServer().isSpawningAnimals()
            && Arrays.stream(Guild.values()).anyMatch(guild -> WildlifeConfig.maxPerPlayer(guild) > 0) && Dimensions.haveAnimals(level))
            for (ServerPlayer player : level.players())
                if (!player.isSpectator())
                    settle(level, player, census, area);
        this.visits.keySet().removeIf(id -> level.getPlayerByUUID(id) == null);
        this.averageMicros += ((System.nanoTime() - start) / 1000.0 - this.averageMicros) * 0.05;
    }

    /** Asked anew each time, so that it follows a simulation distance or config that is changed in a running game. */
    private static SettledArea area(ServerLevel level)
    {
        return SettledArea.of(WildlifeConfig.areaSize(), level.getServer().getPlayerList().getSimulationDistance());
    }

    // ---- counting

    /** How many of each kind are in each region, by region and entity type. */
    static final class Census
    {
        private final Map<Long, Map<EntityType<?>, Integer>> regions = new HashMap<>();
        private final List<WildAnimal> giants = new ArrayList<>();
        final List<WildAnimal> settled = new ArrayList<>();
        /** Those that came for an event. They are in none of the other lists. */
        final List<WildAnimal> attendants = new ArrayList<>();

        private void add(Entity entity)
        {
            if (entity instanceof WildAnimal guest && guest.attendance() != null)
            {
                this.attendants.add(guest);
                return;
            }
            this.regions.computeIfAbsent(ChunkPos.asLong(regionOf(entity.getX()), regionOf(entity.getZ())), key -> new HashMap<>()).merge(entity.getType(), 1, Integer::sum);
            if (!(entity instanceof WildAnimal animal))
                return;
            this.settled.add(animal);
            if (animal.biology().isHuge())
                this.giants.add(animal);
        }

        /**
         * @param event
         *            null for all events
         */
        int countAttendants(ServerPlayer player, SettledArea area, @Nullable WaterEvent event)
        {
            return (int) this.attendants.stream().filter(animal -> (event == null || animal.attendance().event() == event) && animal.distanceToSqr(player) < Mth.square(area.reach())).count();
        }

        int countAttendants(Attendance event, WildSpecies species)
        {
            return (int) this.attendants.stream().filter(animal -> animal.species() == species && animal.attendance().isFor(event.event(), event.number(), event.regionX(), event.regionZ())).count();
        }

        void remove(WildAnimal animal)
        {
            this.regions.get(ChunkPos.asLong(regionOf(animal.getX()), regionOf(animal.getZ()))).merge(animal.getType(), -1, Integer::sum);
            this.giants.remove(animal);
            this.settled.remove(animal);
        }

        /** All that are not yet so far away that they go. One that has just left the regions around the player would else be replaced again and again. */
        private int countGiants(ServerPlayer player, EntityType<?> type, SettledArea area)
        {
            return (int) this.giants.stream().filter(giant -> giant.getType() == type && giant.distanceToSqr(player) < Mth.square(area.reachOfGiants())).count();
        }

        private int count(int regionX, int regionZ, EntityType<?> type)
        {
            return this.regions.getOrDefault(ChunkPos.asLong(regionX, regionZ), Map.of()).getOrDefault(type, 0);
        }
    }

    /** Counts the animals that came by themselves, and takes away those that nobody is near any more. */
    private static Census takeCensus(ServerLevel level, SettledArea area)
    {
        Census census = new Census();
        List<WildAnimal> left = new ArrayList<>();
        for (Entity entity : level.getAllEntities())
        {
            // Those that someone keeps or put there stay, and take no room from the others.
            if (!(entity instanceof WildAnimal fish) || !fish.isSettled())
                continue;
            Entity nearest = level.getNearestPlayer(fish, -1.0);
            boolean isGuest = fish.attendance() != null && !fish.biology().isHuge();
            if (nearest != null && nearest.distanceToSqr(fish) > Mth.square(isGuest ? area.reach() : area.reach(fish.species().habitat().guild(), fish.biology().isHuge())))
                left.add(fish);
            else
                census.add(fish);
        }
        left.forEach(Entity::discard);
        return census;
    }

    static int regionOf(double coordinate)
    {
        return (int) Math.floor(coordinate / WaterSurvey.REGION_SIZE);
    }

    // ---- settling

    /** The waters around one player: what belongs there and what there is. */
    private record Surroundings(List<Region> regions, Map<WildSpecies, Double> levels, Map<WildSpecies, Integer> limits, Map<WildSpecies, Integer> counts)
    {}

    /**
     * @param outsideRuns
     *            from the config, and the phase of the moon with it
     * @param looked
     *            when the water around was last looked at
     */
    record Region(int x, int z, WaterSurvey survey, WaterBody body, int realmSize, boolean landscape, double outsideRuns, int moon, boolean settled, long looked,
        Map<WaterKind, Map<WildSpecies, Double>> communities, Map<WildSpecies, Integer> stock)
    {
        private Region lookedAt(long now)
        {
            return new Region(this.x, this.z, this.survey, this.body, this.realmSize, this.landscape, this.outsideRuns, this.moon, this.settled, now, this.communities, this.stock);
        }

        /** From the nearest edge, in blocks. 0 inside. */
        double distanceTo(Vec3 place)
        {
            double x = (this.x + 0.5) * WaterSurvey.REGION_SIZE - place.x;
            double z = (this.z + 0.5) * WaterSurvey.REGION_SIZE - place.z;
            double half = WaterSurvey.REGION_SIZE * 0.5;
            return Math.hypot(Math.max(0.0, Math.abs(x) - half), Math.max(0.0, Math.abs(z) - half));
        }
    }

    /** A region's stock, worked out again only when its water has been surveyed again or the config has changed. */
    private Region region(ServerLevel level, int x, int z)
    {
        WaterSurvey survey = this.surveyor.survey(level, x, z);
        Realms realms = realms(level);
        boolean settled = Dimensions.haveAnimals(level);
        boolean landscape = WildlifeConfig.regionsFollowLandscape();
        double outsideRuns = WildlifeConfig.salmonOutsideRuns();
        int moon = level.getMoonPhase();
        long now = level.getGameTime();
        long key = ChunkPos.asLong(x, z);
        Region known = this.regions.get(key);
        boolean isSame = known != null && known.survey == survey && known.realmSize == realms.areaSize() && known.landscape == landscape && known.outsideRuns == outsideRuns && known.moon == moon
            && known.settled == settled;
        if (isSame && now >= known.looked && now - known.looked < LOOK_AROUND_TICKS)
            return known;
        WaterBody body = survey.columns().isEmpty() ? WaterBody.alone(x, z, survey) : body(level, x, z);
        Region region;
        if (isSame && known.body.equals(body))
        {
            region = known.lookedAt(now);
        }
        else
        {
            Map<WaterKind, Map<WildSpecies, Double>> communities = settled
                ? Stock.communities(level.getSeed(), body, survey, run -> run.strength(moon, outsideRuns), realms, WildlifeEntities.species())
                : Map.of();
            region = new Region(x, z, survey, body, realms.areaSize(), landscape, outsideRuns, moon, settled, now, communities, Stock.of(level.getSeed(), x, z, survey, communities));
        }
        if (this.regions.size() >= WaterSurveyor.MAX_REMEMBERED)
            this.regions.clear();
        this.regions.put(key, region);
        return region;
    }

    /** How this region's waters continue around it, as far as chunks are loaded there. */
    private WaterBody body(ServerLevel level, int x, int z)
    {
        WaterBody.Region region = new WaterBody.Region(x, z);
        WaterBody.Surveys surveys = (otherX, otherZ) -> this.surveyor.survey(level, otherX, otherZ);
        long cell = Lakes.of(level).cellOf(region, WaterBody.lake(region, surveys));
        int lakeX = ChunkPos.getX(cell);
        int lakeZ = ChunkPos.getZ(cell);
        // An operator who has decided for one end of a lake means that end.
        ChosenRealms chosen = ChosenRealms.of(level);
        boolean isOneRealm = chosen.at(lakeX, lakeZ, Waters.INLAND) == chosen.at(region.cellX(), region.cellZ(), Waters.INLAND);
        return WaterBody.of(region, isOneRealm ? lakeX : region.cellX(), isOneRealm ? lakeZ : region.cellZ(), surveys);
    }

    /** The realms from which one kind of water takes its animals. A river mouth has some for each of the waters that meet there. */
    private static Map<Waters, Set<Realm>> realmsOf(ServerLevel level, Region region, WaterKind kind)
    {
        Map<Waters, Set<Realm>> found = new EnumMap<>(Waters.class);
        for (WaterKind part : kind == WaterKind.ESTUARY ? new WaterKind[]{WaterKind.RIVER, WaterKind.COAST} : new WaterKind[]{kind})
            found.put(Waters.of(part), realms(level).at(region.body.cellX(part), region.body.cellZ(part), part, region.survey.temperature(part), WildlifeEntities.species()));
        return found;
    }

    static Realms realms(ServerLevel level)
    {
        if (!WildlifeConfig.nativeRegions())
            return Realms.MIXED;
        Zones zones = of(level).zones;
        Landscape landscape = WildlifeConfig.regionsFollowLandscape() ? (cellX, cellZ) -> zones.at(level, cellX, cellZ) : Landscape.UNKNOWN;
        return new Realms(level.getSeed(), WildlifeConfig.nativeRegionSize(), ChosenRealms.of(level), landscape);
    }

    /** Which realms the waters around this place take their animals from, their own first. Empty if there is no water. */
    Map<Waters, Set<Realm>> realmsAt(ServerLevel level, BlockPos pos)
    {
        Region region = region(level, regionOf(pos.getX()), regionOf(pos.getZ()));
        Map<Waters, Set<Realm>> found = new EnumMap<>(Waters.class);
        for (WaterKind kind : WaterKind.values())
            if (region.survey.area(kind) > 0.0)
                realmsOf(level, region, kind).forEach((waters, realms) -> found.computeIfAbsent(waters, key -> new LinkedHashSet<>()).addAll(realms));
        return found;
    }

    /** The realm that each of the waters around this place belongs to, without those that fill in. Nearest water first. */
    public Map<Waters, Realm> homeRealms(ServerLevel level, BlockPos pos)
    {
        if (realms(level).isMixed() || !Dimensions.haveAnimals(level))
            return Map.of();
        Region region = region(level, regionOf(pos.getX()), regionOf(pos.getZ()));
        Set<WaterKind> nearest = new LinkedHashSet<>();
        // Whoever walks through a cave does not ask about the river above it, nor the other way round.
        boolean below = WaterSurveyor.isUnderground(level, pos);
        region.survey.columns().stream().filter(column -> column.kind() == WaterKind.CAVE == below)
            .sorted(Comparator.comparingInt(column -> Math.abs(column.x() - pos.getX()) + Math.abs(column.z() - pos.getZ()))).forEach(column -> nearest.add(column.kind()));
        Map<Waters, Realm> homes = new LinkedHashMap<>();
        for (WaterKind kind : nearest)
            realmsOf(level, region, kind).forEach((waters, realms) -> realms.stream().findFirst().ifPresent(realm -> homes.putIfAbsent(waters, realm)));
        return homes;
    }

    /** Animals that no longer belong in these cells go at once, or both kinds would share the water for as long as a player stays. */
    void realmsChanged(ServerLevel level, Collection<Long> cells)
    {
        this.regions.clear();
        List<WildAnimal> strangers = new ArrayList<>();
        for (Entity entity : level.getAllEntities())
            if (entity instanceof WildAnimal fish && fish.isSettled()
                && cells.contains(ChunkPos.asLong(Math.floorDiv(fish.getBlockX(), Community.CELL_SIZE), Math.floorDiv(fish.getBlockZ(), Community.CELL_SIZE)))
                && !region(level, regionOf(fish.getX()), regionOf(fish.getZ())).stock.containsKey(fish.species()))
                strangers.add(fish);
        strangers.forEach(Entity::discard);
    }

    /** How many of a species there is room for in a region, as full as it is now. */
    private static int room(ServerLevel level, Region region, WildSpecies species)
    {
        // Rounded up: how many come is a matter of the limit, and this only of where.
        return (int) Math.ceil(region.stock.getOrDefault(species, 0) * Populations.of(level).levels(region.x, region.z, region.stock).getOrDefault(species.id(), 1.0));
    }

    /** A large shoal feeds in more than one region, so the places of the other small fish of this one do not stop it. But no pond gets more than it can bear. */
    private static int roomForGroup(ServerLevel level, Region region, WildSpecies species)
    {
        int room = room(level, region, species);
        if (species.habitat().guild() != Guild.SMALL_FISH)
            return room;
        int all = region.stock.entrySet().stream().filter(entry -> entry.getKey().habitat().guild() == Guild.SMALL_FISH).mapToInt(Map.Entry::getValue).sum();
        return Math.max(room, (int) (all * SHARE_OF_LARGE_SHOAL));
    }

    private Surroundings lookAround(ServerLevel level, ServerPlayer player, Census census, SettledArea area)
    {
        Collection<WildSpecies> all = WildlifeEntities.species();
        List<Region> regions = new ArrayList<>();
        Map<WildSpecies, Integer> belongs = new LinkedHashMap<>();
        Map<WildSpecies, Double> present = new HashMap<>();
        Map<WildSpecies, Integer> counts = new HashMap<>();
        Map<WildSpecies, Double> distances = new HashMap<>();
        Populations populations = Populations.of(level);
        int centreX = regionOf(player.getX());
        int centreZ = regionOf(player.getZ());
        int around = area.regionsAround();
        for (int x = centreX - around; x <= centreX + around; x++)
        {
            for (int z = centreZ - around; z <= centreZ + around; z++)
            {
                Region region = region(level, x, z);
                Map<String, Double> levels = populations.levels(x, z, region.stock);
                double blocks = region.distanceTo(player.position());
                // In steps, or two species as far away as each other would replace one another with every move of the player.
                double distance = Math.floor(blocks / NEARNESS_STEP);
                region.stock.forEach((species, amount) ->
                {
                    if (blocks >= farthest(area, species))
                        return;
                    distances.merge(species, distance, Math::min);
                    belongs.merge(species, amount, Integer::sum);
                    present.merge(species, amount * levels.getOrDefault(species.id(), 1.0), Double::sum);
                });
                for (WildSpecies species : all)
                    counts.merge(species, census.count(x, z, species.type().get()), Integer::sum);
                if (!region.stock.isEmpty())
                    regions.add(region);
            }
        }
        for (WildSpecies species : all)
            if (species.biology().isHuge())
                counts.put(species, census.countGiants(player, species.type().get(), area));
        present.replaceAll((species, amount) -> amount / belongs.get(species));
        // Only on the player's side of the ground: the caves below a lake would else use up what the lake may have.
        boolean below = WaterSurveyor.isUnderground(level, player.blockPosition());
        Map<WildSpecies, Integer> here = new LinkedHashMap<>(belongs);
        here.keySet().removeIf(species -> species.habitat().isOnlyInCaves() != below);
        return new Surroundings(regions, present, Stock.around(here, present, distances, guild -> WaterEvents.limit(player, census, area, guild)), counts);
    }

    private static double farthest(SettledArea area, WildSpecies species)
    {
        return area.farthest(species.habitat().guild(), species.biology().isHuge());
    }

    /** Adds at most one group, of the species that is furthest below what belongs here. */
    private void settle(ServerLevel level, ServerPlayer player, Census census, SettledArea area)
    {
        boolean arriving = isArriving(player, level.getGameTime());
        Surroundings around = lookAround(level, player, census, area);
        if (this.events.settle(level, player, around.regions, census, area, arriving))
            return;
        List<WildSpecies> missing = around.limits.keySet().stream().filter(species -> around.limits.get(species) - around.counts.get(species) >= smallestGroup(around, species))
            .sorted(Comparator.comparingDouble(species -> (double) around.counts.get(species) / around.limits.get(species))).toList();
        for (WildSpecies species : missing)
        {
            if (!makeRoom(level, player, census, around, species.habitat().guild(), area))
                continue;
            EntityType<?> type = species.type().get();
            int wanted = around.limits.get(species) - around.counts.get(species);
            // Giants roam over all these regions. Bound to the player's own, they could never appear: all of it is too near.
            boolean roams = species.biology().isHuge();
            List<Region> room = roams
                ? around.regions
                : around.regions.stream().filter(
                    region -> region.distanceTo(player.position()) < farthest(area, species) && room(level, region, species) - census.count(region.x, region.z, type) >= smallestGroup(around, species))
                    .toList();
            for (int attempt = 0; attempt < PLACES_TRIED && !room.isEmpty(); attempt++)
            {
                Region region = room.get(level.random.nextInt(room.size()));
                Vec3 place = findPlace(level, player, region, species, arriving, farthest(area, species), kind -> region.communities.getOrDefault(kind, Map.of()).containsKey(species));
                if (place != null && spawnGroup(level, species, place, roams ? wanted : Math.min(wanted, roomForGroup(level, region, species) - census.count(region.x, region.z, type)), null, census))
                    return;
            }
        }
    }

    /**
     * Whoever swims on comes to other species, while those of the last water are still near enough to stay. Those that have no place here any more go
     * first, out of sight, or the server would have to bear both.
     *
     * @return whether another group of the guild can come
     */
    private static boolean makeRoom(ServerLevel level, ServerPlayer player, Census census, Surroundings around, Guild guild, SettledArea area)
    {
        int limit = WaterEvents.limit(player, census, area, guild);
        int surplus = around.limits.keySet().stream().filter(species -> species.habitat().guild() == guild).mapToInt(species -> around.counts.get(species)).sum() - limit;
        if (surplus < 0)
            return true;
        List<WildAnimal> leaving = census.settled.stream()
            .filter(animal -> animal.species().habitat().guild() == guild && around.limits.getOrDefault(animal.species(), 1) == 0 && level.getNearestPlayer(animal, -1.0) == player
                && isOutOfSight(level, animal.position(), animal.biology().isHuge(), animal.biology().isHuge() ? NEAREST_HUGE : NEAREST))
            .sorted(Comparator.<WildAnimal>comparingDouble(animal -> animal.distanceToSqr(player)).reversed()).limit(surplus + (long) MOST_LEAVING).toList();
        for (WildAnimal animal : leaving)
        {
            census.remove(animal);
            animal.discard();
        }
        // Some cannot go as long as somebody looks at them. The newcomers do not wait for all of those.
        return surplus - leaving.size() <= limit * TOLERATED_SURPLUS;
    }

    /**
     * Newcomers wait until there is room for a whole group. Else every fish that is eaten would come back
     * alone, and shoals would slowly fall apart into single fish. A small stock does not wait that long.
     */
    private static int smallestGroup(Surroundings around, WildSpecies species)
    {
        return Mth.clamp(around.limits.get(species) / 3, 1, species.habitat().minGroup());
    }

    private boolean isArriving(ServerPlayer player, long now)
    {
        Visit visit = this.visits.get(player.getUUID());
        boolean isNew = visit == null || visit.position.distanceToSqr(player.position()) > ARRIVAL_DISTANCE * ARRIVAL_DISTANCE || now < visit.arrived;
        long arrived = isNew ? now : visit.arrived;
        this.visits.put(player.getUUID(), new Visit(player.position(), arrived));
        return now - arrived < ARRIVAL_TICKS;
    }

    /**
     * @param waters
     *            in which kinds of water
     */
    @Nullable
    static Vec3 findPlace(ServerLevel level, ServerPlayer player, Region region, WildSpecies species, boolean arriving, double farthest, Predicate<WaterKind> waters)
    {
        Habitat habitat = species.habitat();
        // Chosen among those where it lives: beside a lake, a small cave would hardly ever be drawn.
        List<WaterSurvey.Column> columns = region.survey.suitable(habitat).stream().filter(column -> waters.test(column.kind()))
            // Most of a region can be too far away, and each place tried there would be one less near the player.
            .filter(column -> player.distanceToSqr(column.x() + 0.5, player.getY(), column.z() + 0.5) < Mth.square(farthest)).toList();
        // Those that live on the ground need one they can reach. If there is none, no other place in this region will do either.
        boolean onGround = species.biology().swimStyle() == SwimStyle.BURROWING || species.biology().swimStyle() == SwimStyle.WALKING || species.biology().swimStyle() == SwimStyle.HOLDING;
        if (onGround)
            columns = columns.stream().filter(column -> column.depth() <= habitat.deepest()).toList();
        if (columns.isEmpty())
            return null;
        RandomSource random = level.random;
        List<WaterSurvey.Column> liked = columns.stream().filter(column -> habitat.likes(column.ground())).toList();
        if (!liked.isEmpty() && random.nextDouble() < OVER_LIKED_GROUND)
            columns = liked;
        WaterSurvey.Column column = columns.get(random.nextInt(columns.size()));
        double deepest = Math.min(habitat.deepest(), column.depth() - 0.3);
        double highest = habitat.highest();
        if (species.biology().swimLevel() == SwimLevel.DEEP_BY_DAY && level.isNight())
        {
            // By then they have risen, and would else have to do so before anyone's eyes.
            highest = Math.min(highest, 1.0);
            deepest = Math.min(deepest, SwimLevel.NIGHT_LAYER);
        }
        double below = Math.min(highest + random.nextDouble() * Math.max(0.0, deepest - highest), deepest);
        // Right above the ground, where it lives. The way down would take such a small animal minutes.
        if (onGround)
            below = column.depth() - 0.3;
        if (species.biology().swimStyle() == SwimStyle.FLOATING)
            below = AFLOAT;
        Vec3 place = new Vec3(column.x() + random.nextDouble(), column.surface() - below, column.z() + random.nextDouble());
        BlockPos pos = BlockPos.containing(place);
        // The chunk first: asking about a block in one that is not loaded would load it.
        return level.isPositionEntityTicking(pos) && level.getFluidState(pos).is(FluidTags.WATER) && isUnnoticed(level, place, arriving, species.biology(), farthest) ? place : null;
    }

    /** Whether a group can appear here without anyone seeing it happen, and near enough to be found. */
    static boolean isUnnoticed(ServerLevel level, Vec3 place, boolean arriving, FishBiology biology, double farthest)
    {
        boolean huge = biology.isHuge();
        double nearest = arriving ? NEAREST_ON_ARRIVAL + (huge ? biology.typicalLength() / 100.0 : 0.0) : huge ? NEAREST_HUGE : NEAREST;
        List<ServerPlayer> watching = watching(level);
        return watching.stream().anyMatch(player -> player.getEyePosition().distanceTo(place) < farthest)
            && (arriving ? watching.stream().noneMatch(player -> player.getEyePosition().distanceTo(place) < nearest) : isOutOfSight(level, place, huge, nearest));
    }

    private static List<ServerPlayer> watching(ServerLevel level)
    {
        return level.players().stream().filter(player -> !player.isSpectator()).toList();
    }

    static boolean isOutOfSight(ServerLevel level, Vec3 place, boolean huge)
    {
        return isOutOfSight(level, place, huge, NEAREST);
    }

    private static boolean isOutOfSight(ServerLevel level, Vec3 place, boolean huge, double nearest)
    {
        for (ServerPlayer player : watching(level))
        {
            double distance = player.getEyePosition().distanceTo(place);
            if (distance < nearest || distance < (huge ? OUT_OF_VIEW_OF_HUGE : OUT_OF_VIEW)
                && level.clip(new ClipContext(player.getEyePosition(), place, ClipContext.Block.VISUAL, ClipContext.Fluid.NONE, player)).getType() == HitResult.Type.MISS)
                return false;
        }
        return true;
    }

    /**
     * @param attendance
     *            what they come for, all of them at once, or null if they just live there
     */
    static boolean spawnGroup(ServerLevel level, WildSpecies species, Vec3 place, int most, @Nullable Attendance attendance, Census census)
    {
        Habitat habitat = species.habitat();
        int size = attendance != null ? most : Math.min(most, Shoals.size(habitat, FishBiology.largestShoal(habitat.maxGroup(), WildlifeConfig.shoalSize()), level.random.nextDouble()));
        double spread = (species.biology().isHuge() ? species.biology().typicalLength() / 100.0 : 0.25) * Math.cbrt(size);
        SpawnGroupData group = null;
        int spawned = 0;
        for (int tries = 0; tries < size * 3 && spawned < size; tries++)
        {
            RandomSource random = level.random;
            Vec3 at = spawned == 0 ? place : place.add(random.nextGaussian() * spread, random.nextGaussian() * spread * 0.5, random.nextGaussian() * spread);
            if (species.biology().swimStyle() == SwimStyle.FLOATING || species.biology().isHuge())
                at = new Vec3(at.x, place.y, at.z);
            WildAnimal fish = species.type().get().create(level);
            if (fish == null)
                return false;
            fish.setSettled();
            fish.moveTo(at.x, at.y, at.z, random.nextFloat() * 360.0F, 0.0F);
            BlockPos pos = fish.blockPosition();
            if (!level.isPositionEntityTicking(pos) || !level.getFluidState(pos).is(FluidTags.WATER) || !level.noCollision(fish))
                continue;
            if (fish.needsOpenWater() && !findCourse(fish, random))
                continue;
            group = NaturalSpawn.prepare(fish, level, group);
            if (attendance != null)
                WaterEvents.prepare(fish, attendance);
            // The place was measured for a fish of the length the model has. A giant may not fit into it.
            if (species.biology().isGiant(fish.length()) && !level.noCollision(fish))
                fish.setLength(species.biology().typicalLength());
            if (!level.addFreshEntity(fish))
                continue;
            census.add(fish);
            spawned++;
            // The large old ones live alone, whatever their species does in its youth.
            if (attendance == null && fish.isSolitary())
                break;
        }
        return spawned > 0;
    }

    /** Turns a very long animal so that it lies in the water from snout to tail. */
    private static boolean findCourse(WildAnimal fish, RandomSource random)
    {
        for (int i = 0; i < COURSES_TRIED; i++)
        {
            float yaw = random.nextFloat() * 360.0F;
            if (!OpenWater.fits(fish, fish.position(), yaw))
                continue;
            fish.moveTo(fish.getX(), fish.getY(), fish.getZ(), yaw, 0.0F);
            return true;
        }
        return false;
    }

    // ---- what lives where

    /** Notes that this animal has left its water for good, unless someone put it there. */
    public static void taken(WildAnimal fish)
    {
        if (fish.isSettled() && fish.level() instanceof ServerLevel level)
            of(level).taken(level, fish.blockPosition(), fish.species(), fish.attendance());
    }

    /** The same for one that came for an event, if it did. Those are no part of what the water holds at other times. */
    public void taken(ServerLevel level, BlockPos pos, WildSpecies species, @Nullable Attendance event)
    {
        if (event == null)
            taken(level, pos, species);
        else
            this.events.lost(event, species);
    }

    /** Notes that one of this species is gone from the water at this place. */
    public void taken(ServerLevel level, BlockPos pos, WildSpecies species)
    {
        // A leftover from before the dimension was taken off the list.
        if (!Dimensions.haveAnimals(level))
            return;
        Region home = home(level, pos, species);
        Populations.of(level).lose(home.x, home.z, species, home.stock);
    }

    /** How full the water at this place is of a species: 1 is the usual number. */
    public double levelAt(ServerLevel level, BlockPos pos, WildSpecies species)
    {
        Region home = home(level, pos, species);
        return Populations.of(level).levels(home.x, home.z, home.stock).getOrDefault(species.id(), 1.0);
    }

    /** The region an animal at this place belongs to. Where none of its kind live, it has come from next door. */
    private Region home(ServerLevel level, BlockPos pos, WildSpecies species)
    {
        int x = regionOf(pos.getX());
        int z = regionOf(pos.getZ());
        Region here = region(level, x, z);
        if (here.stock.containsKey(species))
            return here;
        Region nearest = here;
        double least = Double.MAX_VALUE;
        for (int otherX = x - 1; otherX <= x + 1; otherX++)
        {
            for (int otherZ = z - 1; otherZ <= z + 1; otherZ++)
            {
                double distance = pos.distToCenterSqr((otherX + 0.5) * WaterSurvey.REGION_SIZE, pos.getY(), (otherZ + 0.5) * WaterSurvey.REGION_SIZE);
                if (distance >= least)
                    continue;
                Region other = region(level, otherX, otherZ);
                if (!other.stock.containsKey(species))
                    continue;
                nearest = other;
                least = distance;
            }
        }
        return nearest;
    }

    /** The species in the water at this place, each with its share of its guild. Empty if none live there. */
    public Map<WildSpecies, Double> communityAt(ServerLevel level, BlockPos pos)
    {
        if (!Dimensions.haveAnimals(level))
            return Map.of();
        Region region = region(level, regionOf(pos.getX()), regionOf(pos.getZ()));
        WaterSurvey.Column here = region.survey.nearest(pos.getX(), pos.getY(), pos.getZ());
        if (here == null)
            return Map.of();
        Map<WildSpecies, Double> community = new LinkedHashMap<>(region.communities.get(here.kind()));
        community.keySet().removeIf(species -> here.depth() < species.habitat().minWaterDepth() || species.habitat().room() > 0 && !region.survey.suitable(species.habitat()).contains(here));
        return community;
    }

    /** The kind of water at this place, or null if it is none that the spawner knows, as in a well. */
    @Nullable
    public WaterKind kindAt(ServerLevel level, BlockPos pos)
    {
        WaterSurvey.Column here = this.surveyor.survey(level, regionOf(pos.getX()), regionOf(pos.getZ())).nearest(pos.getX(), pos.getY(), pos.getZ());
        return here == null ? null : here.kind();
    }

    // ---- events

    /** Lets an event happen in the water at this place, or returns null if there are no animals for it. */
    @Nullable
    Occasion<WildSpecies> startEvent(ServerLevel level, BlockPos pos, WaterEvent event)
    {
        return this.events.start(level, region(level, regionOf(pos.getX()), regionOf(pos.getZ())), event);
    }

    int stopEvents()
    {
        return this.events.stop();
    }

    /** What happens around this place. */
    List<Occasion<WildSpecies>> eventsAround(ServerLevel level, BlockPos pos, int regions)
    {
        List<Occasion<WildSpecies>> found = new ArrayList<>();
        for (int x = -regions; x <= regions; x++)
            for (int z = -regions; z <= regions; z++)
                found.addAll(this.events.in(level, region(level, regionOf(pos.getX()) + x, regionOf(pos.getZ()) + z)));
        return found;
    }

    // ---- report

    /** How long one round takes, on average over the last ones. */
    public double averageMicros()
    {
        return this.averageMicros;
    }

    /** What the spawner knows about a player's surroundings, for tests and tuning. */
    public record Report(Map<WaterKind, Double> areas, Map<WaterKind, Set<Realm>> realms, double landTemperature, double seaTemperature, Map<String, Double> community, Map<String, Integer> belongs,
        Map<String, Double> levels, Map<String, Integer> limits, Map<String, Integer> counts, double areaSize, double averageMicros)
    {}

    public Report report(ServerLevel level, ServerPlayer player)
    {
        SettledArea area = area(level);
        Census census = takeCensus(level, area);
        Surroundings around = lookAround(level, player, census, area);
        Region region = region(level, regionOf(player.getX()), regionOf(player.getZ()));
        WaterSurvey here = region.survey;
        Map<WaterKind, Double> areas = new LinkedHashMap<>();
        Map<WaterKind, Set<Realm>> realms = new LinkedHashMap<>();
        Map<String, Double> community = new LinkedHashMap<>();
        for (WaterKind kind : WaterKind.values())
        {
            if (here.area(kind) <= 0.0)
                continue;
            areas.put(kind, here.area(kind));
            realms.put(kind, realmsOf(level, region, kind).values().stream().flatMap(Set::stream).collect(Collectors.toCollection(LinkedHashSet::new)));
            region.communities.getOrDefault(kind, Map.of()).forEach((species, share) -> community.put(kind + "/" + species.id(), share));
        }
        Map<String, Integer> belongs = new LinkedHashMap<>();
        around.regions.forEach(other -> other.stock.forEach((species, amount) -> belongs.merge(species.id(), amount, Integer::sum)));
        return new Report(areas, realms, here.landTemperature(), here.seaTemperature(), community, belongs, byId(around.levels), byId(around.limits), byId(around.counts), 2.0 * area.reach(),
            this.averageMicros);
    }

    private static <T> Map<String, T> byId(Map<WildSpecies, T> amounts)
    {
        Map<String, T> named = new LinkedHashMap<>();
        amounts.forEach((species, amount) -> named.put(species.id(), amount));
        return named;
    }
}
