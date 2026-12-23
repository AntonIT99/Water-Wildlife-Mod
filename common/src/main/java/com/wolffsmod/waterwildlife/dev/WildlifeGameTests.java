package com.wolffsmod.waterwildlife.dev;

import com.mojang.logging.LogUtils;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.WaterSurvey;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.fishing.Angling;
import com.wolffsmod.waterwildlife.fishing.Bait;
import com.wolffsmod.waterwildlife.item.Fillets;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.platform.StackData;
import com.wolffsmod.waterwildlife.platform.TestPlayers;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import org.slf4j.Logger;

import net.minecraft.core.BlockPos;
import net.minecraft.gametest.framework.GameTest;
import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.projectile.FishingHook;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.MobBucketItem;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.List;

/** What only a running server can tell. Both versions run these with {@code runGameTestServer}. */
public final class WildlifeGameTests
{
    private static final Logger LOGGER = LogUtils.getLogger();
    private static final String BASIN = "basin";
    private static final int WIDTH = 21;
    private static final int WATER = 5;
    private static final BlockPos MIDDLE = new BlockPos(10, 3, 10);
    private static final double LENGTH = 33.4;
    /** Waters for the tests that need a whole region: far from the basins and from each other. */
    private static final int FIRST_LAKE = 20;
    private static final int LAKE_DEPTH = 6;

    /** The most that one of our animals may cost, measured in cod. In milliseconds it would judge the computer. */
    private static final double COST_LIMIT = 1.5;
    private static final int COUNTED_ANIMALS = 240;
    private static final int PLAYERS = 4;

    private WildlifeGameTests()
    {}

    // ---- items

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aKilledFishIsAsLongAsItWas(GameTestHelper helper)
    {
        fill(helper);
        for (WildSpecies species : WildlifeEntities.species())
        {
            WildFish fish = add(helper.getLevel(), species, helper.absoluteVec(Vec3.atCenterOf(MIDDLE)), LENGTH);
            fish.hurt(helper.getLevel().damageSources().genericKill(), Float.MAX_VALUE);
        }
        helper.succeedWhen(() ->
        {
            List<ItemStack> dropped = items(helper);
            for (WildSpecies species : WildlifeEntities.species())
                helper.assertTrue(dropped.stream().anyMatch(stack -> WildlifeItems.speciesOf(stack) == species && StackData.length(stack) == 33), "No " + species.id() + " of 33 cm among " + dropped);
        });
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aFishCanBeCutIntoFillets(GameTestHelper helper)
    {
        WildSpecies pike = species("northern_pike");
        ItemStack fillets = Fillets.cut(List.of(ItemStack.EMPTY, FishStacks.of(pike, 110.0)));
        helper.assertTrue(fillets.is(WildlifeItems.RAW_FISH_FILLET.get()) && fillets.getCount() == 9, "A pike of 110 cm gave " + fillets);
        helper.assertTrue(Fillets.cut(List.of(FishStacks.of(pike, 110.0), new ItemStack(Items.STICK))).isEmpty(), "A stick was cut up too");
        for (String recipe : List.of("raw_fish_fillet", "cooked_fish_fillet", "cooked_fish_fillet_from_smoking", "cooked_fish_fillet_from_campfire_cooking"))
            helper.assertTrue(helper.getLevel().getRecipeManager().byKey(WaterWildlife.id(recipe)).isPresent(), "There is no recipe " + recipe);
        helper.succeed();
    }

    // ---- keeping a fish

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aFishIsTheSameAfterLoading(GameTestHelper helper)
    {
        for (WildSpecies species : WildlifeEntities.species())
        {
            WildFish fish = create(helper.getLevel(), species, LENGTH);
            fish.setHealth(0.5F);
            fish.setFromBucket(true);
            WildFish loaded = create(helper.getLevel(), species, species.biology().typicalLength());
            loaded.load(fish.saveWithoutId(new CompoundTag()));
            helper.assertTrue(Math.abs(loaded.length() - LENGTH) < 0.01 && loaded.getHealth() == 0.5F && loaded.fromBucket(), species.id() + " changed on loading");
        }
        helper.succeed();
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aFishIsTheSameAfterABucket(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 1.5)));
        // In creative mode, vanilla leaves the water bucket in the hand and puts the full one into the inventory.
        player.getAbilities().instabuild = false;
        WildFish fish = add(level, species("european_perch"), helper.absoluteVec(Vec3.atCenterOf(MIDDLE)), LENGTH);
        fish.setHealth(0.5F);
        fish.setCustomName(Component.literal("Paul"));
        player.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.WATER_BUCKET));
        fish.interact(player, InteractionHand.MAIN_HAND);

        ItemStack bucket = player.getMainHandItem();
        helper.assertTrue(fish.isRemoved(), "The fish is still in the water");
        helper.assertTrue(bucket.is(WildlifeItems.bucket(fish.species())), "In the hand is " + bucket);
        ((MobBucketItem) bucket.getItem()).checkExtraContent(null, level, bucket, helper.absolutePos(MIDDLE));
        List<WildFish> released = fish(helper);
        player.discard();
        helper.assertTrue(released.size() == 1, released.size() + " fish came out");
        WildFish again = released.get(0);
        helper.assertTrue(Math.abs(again.length() - LENGTH) < 0.01, "It is now " + again.length() + " cm long");
        helper.assertTrue(again.getHealth() == 0.5F, "Its health is now " + again.getHealth());
        helper.assertTrue(again.hasCustomName() && "Paul".equals(again.getCustomName().getString()), "It has lost its name");
        helper.assertTrue(!again.isWild(), "It counts as a wild one");
        helper.succeed();
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aLongFishDoesNotFitIntoABucket(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 1.5)));
        WildFish pike = add(helper.getLevel(), species("northern_pike"), helper.absoluteVec(Vec3.atCenterOf(MIDDLE)), 80.0);
        player.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.WATER_BUCKET));
        boolean handled = pike.interact(player, InteractionHand.MAIN_HAND).consumesAction();
        ItemStack held = player.getMainHandItem().copy();
        player.discard();
        helper.assertTrue(handled && !pike.isRemoved() && held.is(Items.WATER_BUCKET), "The pike is gone, or the bucket is");
        helper.succeed();
    }

    // ---- fishing

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 3000)
    public static void aPerchThatSwimsNearbyIsCaught(GameTestHelper helper)
    {
        catchOneOf(helper, "european_perch", 4, 31.0);
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 3000)
    public static void aPikeThatLiesNearbyIsCaught(GameTestHelper helper)
    {
        catchOneOf(helper, "northern_pike", 1, 74.0);
    }

    private static void catchOneOf(GameTestHelper helper, String id, int amount, double length)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        List<WildFish> fish = new ArrayList<>();
        for (int i = 0; i < amount; i++)
            fish.add(add(level, species(id), helper.absoluteVec(new Vec3(5.5 + i, 2.5, 5.5)), length));
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 1.5)));
        player.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.FISHING_ROD));
        FishingHook hook = new FishingHook(player, level, 0, 0);
        hook.setPos(helper.absoluteVec(new Vec3(12.5, WATER + 1.2, 12.5)));
        hook.setDeltaMovement(Vec3.ZERO);
        level.addFreshEntity(hook);
        helper.onEachTick(() ->
        {
            Bait bait = Angling.of(hook);
            if (bait == null || hook.nibble <= 0 || fish.stream().noneMatch(bait::isBiter))
                return;
            hook.retrieve(player.getMainHandItem());
            player.discard();
        });
        helper.succeedWhen(() ->
        {
            helper.assertTrue(hook.isRemoved(), "Nothing has bitten");
            helper.assertTrue(fish.stream().filter(WildFish::isAlive).count() == amount - 1, "The wrong number of fish is left");
            List<ItemStack> caught = level.getEntitiesOfClass(ItemEntity.class, bounds(helper).inflate(8.0)).stream().map(ItemEntity::getItem).toList();
            helper.assertTrue(caught.stream().anyMatch(stack -> WildlifeItems.speciesOf(stack) == species(id) && StackData.length(stack) == (int) length), "The rod brought " + caught);
        });
    }

    // ---- whole waters

    /** On a server without a player nothing spawns, so this one gets a player and a lake. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.spawning", timeoutTicks = 1200)
    public static void aLakeFillsWithWhatLivesInIt(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        BlockPos lake = lakeWithFish(level);
        ServerPlayer player = player(helper, Vec3.atCenterOf(lake.above(3)));
        level.getGameRules().getRule(GameRules.RULE_DOMOBSPAWNING).set(true, level.getServer());
        helper.succeedWhen(() ->
        {
            List<WildFish> settled = level.getEntitiesOfClass(WildFish.class, new AABB(lake).inflate(60.0));
            helper.assertTrue(settled.size() >= 3, settled.size() + " fish live in the lake: " + WildlifeSpawner.of(level).report(level, player));
            var community = WildlifeSpawner.of(level).communityAt(level, lake);
            for (WildFish fish : settled)
                helper.assertTrue(community.containsKey(fish.species()) && fish.isInWater(), fish.species().id() + " does not belong here");
            level.getGameRules().getRule(GameRules.RULE_DOMOBSPAWNING).set(false, level.getServer());
            player.discard();
        });
    }

    /**
     * Four players in four full waters. The figures are in the log, whether the test passes or not. Vanilla's
     * cod beside them tell how much of it any fish would cost, and how fast this computer is.
     */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.cost", timeoutTicks = 1200)
    public static void aFullServerStaysWithinItsBudget(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        List<WildSpecies> all = WildlifeEntities.species();
        List<Entity> animals = new ArrayList<>();
        List<Entity> cod = new ArrayList<>();
        List<ServerPlayer> players = new ArrayList<>();
        for (int i = 0; i < PLAYERS; i++)
        {
            BlockPos lake = lake(level, FIRST_LAKE + 4 * (i + 1));
            players.add(player(helper, Vec3.atCenterOf(lake.above(3))));
            for (int j = 0; j < COUNTED_ANIMALS / PLAYERS; j++)
            {
                WildSpecies species = all.get(j % all.size());
                animals.add(add(level, species, somewhereIn(lake, level), species.biology().typicalLength()));
                Entity fish = EntityType.COD.create(level);
                fish.setPos(somewhereIn(lake, level));
                level.addFreshEntity(fish);
                cod.add(fish);
            }
        }
        List<Double> ours = new ArrayList<>();
        List<Double> vanilla = new ArrayList<>();
        // The first ticks show how fast Java compiles, not how fast the fish are.
        helper.onEachTick(() ->
        {
            double fish = millisToTick(level, animals);
            double others = millisToTick(level, cod);
            if (helper.getTick() < 400)
                return;
            ours.add(fish);
            vanilla.add(others);
        });
        helper.runAfterDelay(700, () ->
        {
            double spawner = WildlifeSpawner.of(level).averageMicros() / 1000.0 / WildlifeSpawner.INTERVAL;
            double perTick = median(ours) + spawner;
            long alive = animals.stream().filter(Entity::isAlive).count();
            long codAlive = cod.stream().filter(Entity::isAlive).count();
            double inCod = perTick / alive / (median(vanilla) / codAlive);
            LOGGER.info("{} animals around {} players cost {} ms per tick, {} ms of it for the spawner; {} cod cost {} ms", alive, PLAYERS, String.format("%.3f", perTick),
                String.format("%.3f", spawner), codAlive, String.format("%.3f", median(vanilla)));
            animals.forEach(Entity::discard);
            cod.forEach(Entity::discard);
            players.forEach(ServerPlayer::discard);
            helper.assertTrue(alive > COUNTED_ANIMALS / 2, "Only " + alive + " animals were left to measure");
            helper.assertTrue(inCod < COST_LIMIT, "One of our animals costs as much as " + inCod + " cod");
            helper.succeed();
        });
    }

    private static double millisToTick(ServerLevel level, List<Entity> animals)
    {
        long start = System.nanoTime();
        for (Entity animal : animals)
            if (animal.isAlive())
                level.tickNonPassenger(animal);
        return (System.nanoTime() - start) / 1.0e6;
    }

    /** Not the average, which a single pause of the garbage collector would decide. */
    private static double median(List<Double> values)
    {
        return values.stream().sorted().skip(values.size() / 2).findFirst().orElse(Double.NaN);
    }

    private static Vec3 somewhereIn(BlockPos lake, ServerLevel level)
    {
        return Vec3.atCenterOf(lake.offset(level.random.nextInt(41) - 20, -2, level.random.nextInt(41) - 20));
    }

    // ---- tools

    private static WildSpecies species(String id)
    {
        return WildlifeEntities.species().stream().filter(species -> species.id().equals(id)).findFirst().orElseThrow();
    }

    private static WildFish create(ServerLevel level, WildSpecies species, double length)
    {
        WildFish fish = (WildFish) species.type().get().create(level);
        fish.setLength(length);
        return fish;
    }

    /** Not through the helper, which makes its animals stay for good: then they are no wild ones. */
    private static WildFish add(ServerLevel level, WildSpecies species, Vec3 place, double length)
    {
        WildFish fish = create(level, species, length);
        fish.setPos(place);
        level.addFreshEntity(fish);
        return fish;
    }

    private static ServerPlayer player(GameTestHelper helper, Vec3 place)
    {
        ServerPlayer player = TestPlayers.join(helper);
        player.setNoGravity(true);
        player.teleportTo(place.x, place.y, place.z);
        // Usually the client's answer does this.
        helper.getLevel().getChunkSource().move(player);
        return player;
    }

    /** Water with a rim of glass around it. */
    private static void fill(GameTestHelper helper)
    {
        for (int x = 0; x < WIDTH; x++)
            for (int z = 0; z < WIDTH; z++)
                for (int y = 1; y <= WATER; y++)
                    helper.setBlock(new BlockPos(x, y, z), y == 1 || x == 0 || z == 0 || x == WIDTH - 1 || z == WIDTH - 1 ? Blocks.GLASS : Blocks.WATER);
    }

    /** The climate differs from seed to seed and place to place, and in the heat none of our fish live. */
    private static BlockPos lakeWithFish(ServerLevel level)
    {
        for (int region = FIRST_LAKE; region > -FIRST_LAKE; region -= 4)
        {
            BlockPos lake = lake(level, region);
            if (!WildlifeSpawner.of(level).communityAt(level, lake).isEmpty())
                return lake;
        }
        throw new IllegalStateException("There is no temperate climate far and wide");
    }

    /** Digs a lake that takes up most of a region, and returns the middle of its surface. */
    private static BlockPos lake(ServerLevel level, int region)
    {
        int x = region * WaterSurvey.REGION_SIZE;
        int z = FIRST_LAKE * WaterSurvey.REGION_SIZE;
        int margin = 6;
        // Loaded at once, and kept loaded so that the animals in it live.
        for (int chunkX = 0; chunkX < WaterSurvey.REGION_SIZE >> 4; chunkX++)
            for (int chunkZ = 0; chunkZ < WaterSurvey.REGION_SIZE >> 4; chunkZ++)
                level.setChunkForced((x >> 4) + chunkX, (z >> 4) + chunkZ, true);
        int surface = level.getHeight(Heightmap.Types.MOTION_BLOCKING, x, z) + LAKE_DEPTH;
        int last = WaterSurvey.REGION_SIZE - 1 - margin;
        for (int dx = margin; dx <= last; dx++)
        {
            for (int dz = margin; dz <= last; dz++)
            {
                boolean rim = dx == margin || dz == margin || dx == last || dz == last;
                for (int dy = 0; dy < LAKE_DEPTH; dy++)
                    level.setBlock(new BlockPos(x + dx, surface - dy, z + dz), rim ? Blocks.STONE.defaultBlockState() : Blocks.WATER.defaultBlockState(), Block.UPDATE_CLIENTS);
            }
        }
        return new BlockPos(x + WaterSurvey.REGION_SIZE / 2, surface, z + WaterSurvey.REGION_SIZE / 2);
    }

    private static AABB bounds(GameTestHelper helper)
    {
        return new AABB(helper.absolutePos(BlockPos.ZERO)).minmax(new AABB(helper.absolutePos(new BlockPos(WIDTH, 8, WIDTH))));
    }

    private static List<ItemStack> items(GameTestHelper helper)
    {
        return helper.getLevel().getEntitiesOfClass(ItemEntity.class, bounds(helper)).stream().map(ItemEntity::getItem).toList();
    }

    private static List<WildFish> fish(GameTestHelper helper)
    {
        return helper.getLevel().getEntitiesOfClass(WildFish.class, bounds(helper), WildFish::isAlive);
    }
}
