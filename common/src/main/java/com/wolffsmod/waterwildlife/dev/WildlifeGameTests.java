package com.wolffsmod.waterwildlife.dev;

import com.mojang.logging.LogUtils;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;
import com.wolffsmod.waterwildlife.aquarium.AquariumEntity;
import com.wolffsmod.waterwildlife.aquarium.CubeEntity;
import com.wolffsmod.waterwildlife.biology.Ashore;
import com.wolffsmod.waterwildlife.biology.ColourVariant;
import com.wolffsmod.waterwildlife.diving.DivingRules;
import com.wolffsmod.waterwildlife.diving.DivingTankItem;
import com.wolffsmod.waterwildlife.ecology.BreedingNeed;
import com.wolffsmod.waterwildlife.ecology.Community;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.ecology.WaterSurvey;
import com.wolffsmod.waterwildlife.ecology.Waters;
import com.wolffsmod.waterwildlife.entity.Attendance;
import com.wolffsmod.waterwildlife.entity.Posture;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.entity.ai.AshoreGoal;
import com.wolffsmod.waterwildlife.entity.ai.RockGoal;
import com.wolffsmod.waterwildlife.entity.ai.StarfishGoal;
import com.wolffsmod.waterwildlife.fishing.Angling;
import com.wolffsmod.waterwildlife.fishing.Bait;
import com.wolffsmod.waterwildlife.guide.FieldGuide;
import com.wolffsmod.waterwildlife.guide.Journal;
import com.wolffsmod.waterwildlife.guide.LocalWaters;
import com.wolffsmod.waterwildlife.guide.TankReport;
import com.wolffsmod.waterwildlife.guide.Watching;
import com.wolffsmod.waterwildlife.item.Fillets;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.platform.StackData;
import com.wolffsmod.waterwildlife.platform.TestPlayers;
import com.wolffsmod.waterwildlife.platform.TestSpawns;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeBlocks;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import com.wolffsmod.waterwildlife.world.ChosenRealms;
import com.wolffsmod.waterwildlife.world.OtherAquatics;
import com.wolffsmod.waterwildlife.world.Populations;
import com.wolffsmod.waterwildlife.world.Tank;
import com.wolffsmod.waterwildlife.world.Tanks;
import com.wolffsmod.waterwildlife.world.VanillaAquatic;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import org.jetbrains.annotations.Nullable;
import org.slf4j.Logger;

import net.minecraft.commands.arguments.EntityAnchorArgument;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.gametest.framework.GameTest;
import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.tags.FluidTags;
import net.minecraft.tags.ItemTags;
import net.minecraft.util.Mth;
import net.minecraft.world.Difficulty;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.MobSpawnType;
import net.minecraft.world.entity.item.FallingBlockEntity;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.projectile.FishingHook;
import net.minecraft.world.entity.vehicle.Boat;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.MobBucketItem;
import net.minecraft.world.item.context.UseOnContext;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.LeavesBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.stream.IntStream;

/** What only a running server can tell. Both versions run these with {@code runGameTestServer}. */
public final class WildlifeGameTests
{
    private static final Logger LOGGER = LogUtils.getLogger();
    private static final String BASIN = "basin";
    private static final int WIDTH = 21;
    private static final int WATER = 5;
    /** Farther than fish let a calm diver come, closer than they let one in a hurry. */
    private static final double DIVER_DISTANCE = 2.6;
    private static final int CALM_TICKS = 60;
    private static final int LID = 9;
    private static final BlockPos MIDDLE = new BlockPos(10, 3, 10);
    private static final double LENGTH = 33.4;
    private static final int LONGEST_WAIT_FOR_A_BITE = 40;
    /** Waters for the tests that need a whole region: far from the basins and from each other. */
    private static final int FIRST_LAKE = 20;
    private static final int LAKE_DEPTH = 6;
    private static final long NOON = 6000;
    private static final long MIDNIGHT = 18000;

    /** The most that one of our animals may cost, measured in cod. In milliseconds it would judge the computer. */
    private static final double COST_LIMIT = 1.5;
    private static final int COUNTED_ANIMALS = 240;
    private static final int PLAYERS = 4;

    private WildlifeGameTests()
    {}

    /** A length in cm that this species reaches, but not its usual one, and no whole number. */
    private static double largeOne(WildSpecies species)
    {
        return Math.floor(0.5 * (species.biology().typicalLength() + species.biology().usualMaxLength())) + 0.4;
    }

    // ---- items

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aKilledFishIsAsLongAsItWas(GameTestHelper helper)
    {
        fill(helper);
        for (WildSpecies species : WildlifeEntities.species())
        {
            WildAnimal fish = add(helper.getLevel(), species, helper.absoluteVec(Vec3.atCenterOf(MIDDLE)), largeOne(species));
            fish.hurt(helper.getLevel().damageSources().genericKill(), Float.MAX_VALUE);
        }
        helper.succeedWhen(() ->
        {
            List<ItemStack> dropped = items(helper);
            for (WildSpecies species : WildlifeEntities.species())
            {
                if (species.biology().isSpared())
                {
                    helper.assertTrue(dropped.stream().noneMatch(stack -> WildlifeItems.speciesOf(stack) == species), "A dead " + species.id() + " left something");
                    continue;
                }
                int length = (int) largeOne(species);
                helper.assertTrue(dropped.stream().anyMatch(stack -> WildlifeItems.speciesOf(stack) == species && StackData.length(stack) == length),
                    "No " + species.id() + " of " + length + " cm among " + dropped);
            }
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

    /** It is no fish, for cooks as little as for the tags that other mods read. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void anOctopusIsCutIntoItsArms(GameTestHelper helper)
    {
        ItemStack octopus = FishStacks.of(species("common_octopus"), 130.0);
        ItemStack arms = Fillets.cut(List.of(octopus));
        helper.assertTrue(arms.is(WildlifeItems.RAW_OCTOPUS_ARM.get()) && arms.getCount() == 8, "An octopus of 130 cm gave " + arms);
        helper.assertTrue(!octopus.is(ItemTags.FISHES), "It counts as a fish");
        for (String recipe : List.of("raw_octopus_arm", "cooked_octopus_arm", "cooked_octopus_arm_from_smoking", "cooked_octopus_arm_from_campfire_cooking"))
            helper.assertTrue(helper.getLevel().getRecipeManager().byKey(WaterWildlife.id(recipe)).isPresent(), "There is no recipe " + recipe);
        helper.succeed();
    }

    // ---- keeping a fish

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aFishIsTheSameAfterLoading(GameTestHelper helper)
    {
        for (WildSpecies species : WildlifeEntities.species())
        {
            double length = largeOne(species);
            WildAnimal fish = create(helper.getLevel(), species, length);
            fish.setHealth(0.5F);
            fish.setFromBucket(true);
            List<ColourVariant> variants = species.biology().variants();
            ColourVariant variant = variants.isEmpty() ? null : variants.get(0);
            fish.setVariant(variant);
            WildAnimal loaded = create(helper.getLevel(), species, species.biology().typicalLength());
            loaded.load(fish.saveWithoutId(new CompoundTag()));
            helper.assertTrue(Math.abs(loaded.length() - length) < 0.01 && loaded.getHealth() == 0.5F && loaded.fromBucket() && loaded.variant() == variant, species.id() + " changed on loading");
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
        WildAnimal fish = add(level, species("european_perch"), helper.absoluteVec(Vec3.atCenterOf(MIDDLE)), LENGTH);
        fish.setHealth(0.5F);
        fish.setCustomName(Component.literal("Paul"));
        player.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.WATER_BUCKET));
        fish.interact(player, InteractionHand.MAIN_HAND);

        ItemStack bucket = player.getMainHandItem();
        helper.assertTrue(fish.isRemoved(), "The fish is still in the water");
        helper.assertTrue(bucket.is(WildlifeItems.bucket(fish.species())), "In the hand is " + bucket);
        ((MobBucketItem) bucket.getItem()).checkExtraContent(null, level, bucket, helper.absolutePos(MIDDLE));
        List<WildAnimal> released = fish(helper);
        player.discard();
        helper.assertTrue(released.size() == 1, released.size() + " fish came out");
        WildAnimal again = released.get(0);
        helper.assertTrue(Math.abs(again.length() - LENGTH) < 0.01, "It is now " + again.length() + " cm long");
        helper.assertTrue(again.getHealth() == 0.5F, "Its health is now " + again.getHealth());
        helper.assertTrue(again.hasCustomName() && "Paul".equals(again.getCustomName().getString()), "It has lost its name");
        helper.assertTrue(!again.isWild(), "It counts as a wild one");
        helper.succeed();
    }

    /** From its egg into a bucket, out of it again and into the pan, and the usual egg always gives the usual colour. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aRareColourHasItsOwnEggAndStays(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        BlockPos place = helper.absolutePos(MIDDLE);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 1.5)));
        player.getAbilities().instabuild = false;
        for (WildSpecies species : WildlifeEntities.species())
        {
            for (ColourVariant variant : species.biology().variants())
            {
                Item egg = WildlifeItems.spawnEgg(species, variant);
                helper.assertTrue(egg != Items.AIR && egg != WildlifeItems.spawnEgg(species, null), species.id() + " has no egg for " + variant);
                helper.assertTrue(hatch(helper, player, WildlifeItems.spawnEgg(species, null)).variant() == null, "The usual egg gives a rare colour");
                WildAnimal fish = hatch(helper, player, egg);
                helper.assertTrue(fish.variant() == variant && fish.getPickResult().is(egg), "The egg gives " + fish.variant());

                fish.setLength(Math.min(species.biology().typicalLength(), WildAnimal.BUCKET_LENGTH));
                player.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.WATER_BUCKET));
                fish.interact(player, InteractionHand.MAIN_HAND);
                ItemStack bucket = player.getMainHandItem();
                helper.assertTrue(FishStacks.variant(species, bucket) == variant, "The bucket does not show the colour");
                ((MobBucketItem) bucket.getItem()).checkExtraContent(null, level, bucket, place);
                WildAnimal again = fish(helper).stream().filter(one -> one.variant() == variant).findFirst().orElse(null);
                helper.assertTrue(again != null, "It has lost its colour in the bucket");
                again.hurt(level.damageSources().genericKill(), Float.MAX_VALUE);
                helper.assertTrue(items(helper).stream().anyMatch(stack -> FishStacks.variant(species, stack) == variant), "The dead one has lost its colour");
                fish(helper).forEach(Entity::discard);
            }
        }
        player.discard();
        helper.succeed();
    }

    /** Uses a new egg on the ground of the basin, as a player does. */
    private static WildAnimal hatch(GameTestHelper helper, ServerPlayer player, Item egg)
    {
        fish(helper).forEach(Entity::discard);
        ItemStack stack = new ItemStack(egg);
        player.setItemInHand(InteractionHand.MAIN_HAND, stack);
        BlockPos ground = helper.absolutePos(new BlockPos(MIDDLE.getX(), 1, MIDDLE.getZ()));
        stack.useOn(new UseOnContext(player, InteractionHand.MAIN_HAND, new BlockHitResult(Vec3.atCenterOf(ground).add(0.0, 0.5, 0.0), Direction.UP, ground, false)));
        List<WildAnimal> hatched = fish(helper);
        helper.assertTrue(hatched.size() == 1, hatched.size() + " came out of " + egg);
        return hatched.get(0);
    }

    /** Eggs laid by two golden fish, about to hatch. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 400)
    public static void aRareColourIsPassedOn(GameTestHelper helper)
    {
        glass(helper);
        carve(helper, new BlockPos(5, 2, 5), new BlockPos(11, 5, 10));
        WildSpecies species = species("goldfish");
        ColourVariant gold = species.biology().variant("gold");
        WildAnimal mother = add(helper.getLevel(), species, helper.absoluteVec(new Vec3(8.0, 3.5, 7.0)), species.biology().typicalLength());
        mother.setVariant(gold);
        CompoundTag saved = mother.saveWithoutId(new CompoundTag());
        CompoundTag keeping = new CompoundTag();
        keeping.putLong("Brood", 1L);
        keeping.putString("Father", gold.name());
        saved.put("Keeping", keeping);
        mother.load(saved);
        helper.succeedWhen(() ->
        {
            List<WildAnimal> all = fish(helper);
            helper.assertTrue(all.size() > 1, "There are no young yet");
            helper.assertTrue(all.stream().allMatch(fish -> fish.variant() == gold), "Not all young are golden");
        });
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aLongFishDoesNotFitIntoABucket(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 1.5)));
        WildAnimal pike = add(helper.getLevel(), species("northern_pike"), helper.absoluteVec(Vec3.atCenterOf(MIDDLE)), 80.0);
        player.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.WATER_BUCKET));
        boolean handled = pike.interact(player, InteractionHand.MAIN_HAND).consumesAction();
        ItemStack held = player.getMainHandItem().copy();
        player.discard();
        helper.assertTrue(handled && !pike.isRemoved() && held.is(Items.WATER_BUCKET), "The pike is gone, or the bucket is");
        helper.succeed();
    }

    // ---- movement

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void clownfishKeepToTheirCoral(GameTestHelper helper)
    {
        fill(helper);
        helper.getLevel().setDayTime(6000);
        BlockPos coral = new BlockPos(5, 2, 5);
        helper.setBlock(coral, Blocks.TUBE_CORAL_BLOCK);
        helper.setBlock(coral.above(), Blocks.TUBE_CORAL);
        Vec3 home = helper.absoluteVec(Vec3.atCenterOf(coral.above()));
        List<WildAnimal> group = new ArrayList<>();
        for (int i = 0; i < 3; i++)
            group.add(add(helper.getLevel(), species("ocellaris_clownfish"), helper.absoluteVec(new Vec3(10.5 + i * 0.5, 4.5, 10.5)), 8.0));
        double[] way = new double[1];
        Vec3[] last = new Vec3[1];
        long[] arrival = {-1L};
        helper.onEachTick(() ->
        {
            double farthest = group.stream().mapToDouble(fish -> fish.position().distanceTo(home)).max().orElseThrow();
            // How long they take to find the coral and to swim there is left to chance.
            if (arrival[0] < 0L && farthest < 3.0)
                arrival[0] = helper.getTick();
            if (arrival[0] < 0L)
                return;
            helper.assertTrue(farthest < 5.0, "A clownfish is " + farthest + " blocks from its coral");
            Vec3 now = group.get(0).position();
            way[0] += last[0] == null ? 0.0 : now.distanceTo(last[0]);
            last[0] = now;
        });
        helper.succeedWhen(() ->
        {
            helper.assertTrue(arrival[0] >= 0L, "They have not come to their coral");
            helper.assertTrue(helper.getTick() >= arrival[0] + 600L, "They have not been watched for long enough");
            helper.assertTrue(way[0] > 1.0, "The clownfish swam only " + way[0] + " blocks");
        });
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 800)
    public static void anArapaimaComesUpForAir(GameTestHelper helper)
    {
        comesUpForAir(helper, "arapaima", 100.0);
    }

    /** Its mouth lies low, almost under the head. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 800)
    public static void aLungfishComesUpForAir(GameTestHelper helper)
    {
        comesUpForAir(helper, "australian_lungfish", 100.0);
    }

    /** It rests by day, and has to breathe all the same. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 800)
    public static void aRestingCatfishComesUpForAir(GameTestHelper helper)
    {
        comesUpForAir(helper, "african_sharptooth_catfish", 60.0);
    }

    /** A reptile, with its beak far ahead of its shell. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 800)
    public static void aTurtleComesUpForAir(GameTestHelper helper)
    {
        comesUpForAir(helper, "loggerhead_turtle", 60.0);
    }

    /** A mammal that breathes through its snout, and roams through open water as river dolphins do. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 800)
    public static void aManateeComesUpForAir(GameTestHelper helper)
    {
        comesUpForAir(helper, "west_indian_manatee", 200.0);
    }

    /** It crawls over the bottom and has to leave it for that. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 800)
    public static void aGiantSalamanderComesUpForAir(GameTestHelper helper)
    {
        comesUpForAir(helper, "chinese_giant_salamander", 100.0);
    }

    /** From a dry place four blocks from the edge. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 1200)
    public static void aTurtleCrawlsBackToTheWater(GameTestHelper helper)
    {
        fill(helper);
        bank(helper);
        WildAnimal turtle = add(helper.getLevel(), species("loggerhead_turtle"), helper.absoluteVec(new Vec3(13.5, WATER + 1.0, 10.5)), 100.0);
        float health = turtle.getHealth();
        boolean[] lay = {false};
        helper.onEachTick(() -> lay[0] |= turtle.onGround() && !turtle.isInWater());
        helper.succeedWhen(() -> helper.assertTrue(lay[0] && turtle.isInWater() && turtle.getHealth() == health, "It is at " + turtle.position() + " with " + turtle.getHealth() + " of " + health));
    }

    /** Small ones have to get over the same edge, and a crayfish does it too. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 1600)
    public static void aCrayfishAndANewtWalkBackToTheWater(GameTestHelper helper)
    {
        fill(helper);
        bank(helper);
        List<WildAnimal> animals = List.of(add(helper.getLevel(), species("noble_crayfish"), helper.absoluteVec(new Vec3(11.5, WATER + 1.0, 8.5)), 12.0),
            add(helper.getLevel(), species("alpine_newt"), helper.absoluteVec(new Vec3(11.5, WATER + 1.0, 12.5)), 10.0));
        helper.runAfterDelay(20, () -> animals.forEach(animal -> helper.assertTrue(animal.onGround() && !animal.isInWater(), animal.species().id() + " does not lie on the bank")));
        helper.runAfterDelay(30, () -> helper.succeedWhen(() -> animals.forEach(animal -> helper.assertTrue(animal.isInWater() && animal.getHealth() == animal.getMaxHealth(),
            animal.species().id() + " is at " + helper.relativeVec(animal.position()) + " with " + animal.getHealth()))));
    }

    /** Out of the water by day, onto the bank, and back when somebody frightens it. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 3000)
    public static void aPondTurtleBasksUntilItIsFrightened(GameTestHelper helper)
    {
        fill(helper);
        helper.getLevel().setDayTime(6000);
        bank(helper);
        WildFish turtle = (WildFish) add(helper.getLevel(), species("european_pond_turtle"), helper.absoluteVec(new Vec3(8.5, WATER - 1.0, 10.5)), 14.0);
        // Its own goal waits for minutes before the first time.
        turtle.goalSelector.addGoal(0, new AshoreGoal(turtle, Ashore.BASKING, 0));
        boolean[] basked = {false};
        helper.onEachTick(() ->
        {
            turtle.setNoActionTime(0);
            if (!basked[0] && turtle.onGround() && !turtle.isInWater() && turtle.getY() > helper.absoluteVec(new Vec3(0.0, WATER + 0.9, 0.0)).y)
            {
                basked[0] = true;
                turtle.startle(turtle.position().add(1.0, 0.0, 0.0));
            }
        });
        helper.succeedWhen(() -> helper.assertTrue(basked[0] && turtle.isInWater(), (basked[0] ? "It basked and is at " : "It has not basked and is at ") + helper.relativeVec(turtle.position())));
    }

    /** It is slow and light, and has to come up the wall of the bank all the same. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 3600)
    public static void aNewtClimbsOntoTheBank(GameTestHelper helper)
    {
        fill(helper);
        bank(helper);
        WildFish newt = (WildFish) add(helper.getLevel(), species("alpine_newt"), helper.absoluteVec(new Vec3(8.5, 2.0, 10.5)), 9.0);
        // By day and in dry weather, so that the other tests keep theirs.
        newt.goalSelector.addGoal(0, new AshoreGoal(newt, Ashore.BASKING, 0));
        helper.onEachTick(() -> newt.setNoActionTime(0));
        helper.succeedWhen(
            () -> helper.assertTrue(newt.onGround() && !newt.isInWater() && newt.getY() > helper.absoluteVec(new Vec3(0.0, WATER + 0.9, 0.0)).y, "It is at " + helper.relativeVec(newt.position())));
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 400)
    public static void crustaceansShootAwayBackwardsAndCalmDown(GameTestHelper helper)
    {
        fill(helper);
        List<WildFish> animals = List.of((WildFish) add(helper.getLevel(), species("noble_crayfish"), helper.absoluteVec(new Vec3(7.5, 2.0, 7.5)), 12.0),
            (WildFish) add(helper.getLevel(), species("common_prawn"), helper.absoluteVec(new Vec3(13.5, 2.0, 13.5)), 8.0));
        helper.startSequence().thenIdle(20).thenExecute(() -> animals.forEach(animal ->
        {
            animal.startle(animal.position().add(1.0, 0.0, 0.0));
            helper.assertTrue(animal.posture() == Posture.JETTING, animal.species().id() + " is " + animal.posture());
        })).thenWaitUntil(() -> animals.forEach(animal -> helper.assertTrue(animal.posture() != Posture.JETTING, animal.species().id() + " does not calm down"))).thenSucceed();
    }

    /** Vanilla forgets steps as small as these. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 900)
    public static void aStarfishCreepsAsSlowlyAsItShould(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal starfish = add(helper.getLevel(), species("red_starfish"), helper.absoluteVec(new Vec3(8.5, 2.0, 10.5)), 20.0);
        starfish.goalSelector.removeAllGoals(goal -> true);
        Vec3[] start = new Vec3[1];
        helper.runAfterDelay(40, () ->
        {
            start[0] = starfish.position();
            starfish.goTo(start[0].add(3.0, 0.0, 0.0), 1.0);
        });
        // At 2 mm a second.
        helper.runAfterDelay(640, () ->
        {
            double way = starfish.getX() - start[0].x;
            helper.assertTrue(way > 0.04 && way < 0.08, "It came " + way + " blocks far in half a minute");
            helper.succeed();
        });
    }

    /** With its mouth high on the head, it has to bend down to what sits on the bottom. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 400)
    public static void aTriggerfishPicksUpAnUrchin(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal urchin = add(helper.getLevel(), species("purple_sea_urchin"), helper.absoluteVec(new Vec3(10.5, 2.0, 10.5)), 4.5);
        WildAnimal triggerfish = add(helper.getLevel(), species("queen_triggerfish"), helper.absoluteVec(new Vec3(10.5, 2.3, 9.2)), 35.0);
        helper.succeedWhen(() -> helper.assertTrue(urchin.isRemoved() && triggerfish.isAlive() && !triggerfish.isHungry(), "It has not eaten the urchin"));
    }

    /** It draws back into its shell from what comes too near, and a horseshoe crab goes where its front points, unlike a crab. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 400)
    public static void aHermitCrabWithdrawsAndAHorseshoeCrabWalksHeadFirst(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        WildAnimal hermit = add(level, species("common_hermit_crab"), helper.absoluteVec(new Vec3(5.5, 2.0, 5.5)), 2.5);
        WildAnimal horseshoe = add(level, species("atlantic_horseshoe_crab"), helper.absoluteVec(new Vec3(8.5, 2.0, 13.5)), 45.0);
        horseshoe.goalSelector.removeAllGoals(goal -> true);
        horseshoe.goTo(horseshoe.position().add(3.0, 0.0, 0.0), horseshoe.burst());
        double start = horseshoe.getX();
        helper.assertTrue(species("california_sheephead").eats(60.0, species("red_sea_urchin"), 6.0) && !species("salema").eats(45.0, species("red_sea_urchin"), 6.0),
            "The wrong ones eat sea urchins");
        // As divers saw it: large seabreams take urchins up to 4 cm, small ones only the smallest.
        WildSpecies seabream = species("white_seabream");
        helper.assertTrue(seabream.eats(40.0, species("purple_sea_urchin"), 4.0) && seabream.eats(22.0, species("purple_sea_urchin"), 2.0) && !seabream.eats(22.0, species("purple_sea_urchin"), 4.0)
            && !seabream.eats(45.0, species("purple_sea_urchin"), 7.0), "Seabreams eat urchins of the wrong size");
        helper.assertTrue(species("queen_triggerfish").eats(30.0, species("purple_sea_urchin"), 4.5) && !species("queen_triggerfish").eats(60.0, species("salema"), 15.0),
            "A triggerfish does not live on urchins");
        hermit.startle(hermit.position().add(1.0, 0.0, 0.0));
        boolean[] withdrew = new boolean[1];
        helper.onEachTick(() -> withdrew[0] |= hermit.posture() == Posture.WITHDRAWN);
        helper.succeedWhen(() ->
        {
            helper.assertTrue(withdrew[0], "It is " + hermit.posture());
            helper.assertTrue(horseshoe.getX() - start > 1.0, "It came " + (horseshoe.getX() - start) + " blocks far");
            // The way leads to the east, which is a yaw of -90.
            helper.assertTrue(Mth.sin(-horseshoe.getYRot() * Mth.DEG_TO_RAD) > 0.95F, "It is turned to " + horseshoe.getYRot());
        });
    }

    /** Dry sand of ten blocks by nine as high as the water. */
    private static void bank(GameTestHelper helper)
    {
        for (int x = 10; x <= 19; x++)
            for (int z = 6; z <= 14; z++)
                for (int y = 2; y <= WATER; y++)
                    helper.setBlock(new BlockPos(x, y, z), Blocks.SAND);
    }

    /** It starts at the bottom and is due for a breath. */
    private static void comesUpForAir(GameTestHelper helper, String species, double length)
    {
        fill(helper);
        WildAnimal fish = add(helper.getLevel(), species(species), helper.absoluteVec(new Vec3(10.5, 2.2, 10.5)), length);
        fish.runOutOfAir();
        double surface = helper.absoluteVec(new Vec3(0.0, 5.8, 0.0)).y;
        double[] highest = {Double.NEGATIVE_INFINITY};
        helper.onEachTick(() -> highest[0] = Math.max(highest[0], fish.mouth().y));
        helper.succeedWhen(() ->
        {
            helper.assertTrue(!fish.needsAir(), "It has not breathed; its mouth came up to " + (highest[0] - surface) + " blocks from the surface");
            helper.assertTrue(highest[0] > surface - 0.1, "It breathed under water");
            helper.assertTrue(!fish.isMouthOpen() && fish.mouth().y < surface - 1.0, "It has not gone down again");
            helper.assertTrue(fish.isInWater(), "It has left the water");
        });
    }

    // ---- giants

    /** Its own box is but its middle, so whoever strikes at head or tail has to hit a part. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aWhaleIsHitAnywhereAlongItsBody(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal whale = add(helper.getLevel(), species("sperm_whale"), helper.absoluteVec(new Vec3(10.5, 2.5, 10.5)), 1100.0);
        whale.setNoAi(true);
        helper.runAfterDelay(2, () ->
        {
            Entity tail = whale.getParts()[0];
            Entity head = whale.getParts()[whale.getParts().length - 1];
            helper.assertTrue(!whale.isPickable() && head.isPickable() && tail.isPickable(), "It is hit in the wrong place");
            helper.assertTrue(head.distanceTo(tail) > 7.0F && head.getBoundingBox().contains(whale.position().add(whale.heading().scale(4.6)).add(0.0, 0.5 * whale.getBbHeight(), 0.0)),
                "From tail to head there are " + head.distanceTo(tail) + " blocks");
            helper.assertTrue(helper.getLevel().getEntities((Entity) null, head.getBoundingBox(), entity -> entity == head).size() == 1, "The level does not know its head");
            float health = whale.getHealth();
            head.hurt(helper.getLevel().damageSources().generic(), 5.0F);
            helper.assertTrue(whale.getHealth() == health - 5.0F, "A blow on its head left it " + whale.getHealth() + " of " + health);
            helper.succeed();
        });
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 1200)
    public static void aWhaleComesUpToBlow(GameTestHelper helper)
    {
        comesUpToBlow(helper, "sperm_whale", 750.0);
    }

    /** Small enough to follow paths, and those end at whole blocks. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 1200)
    public static void aRiverDolphinComesUpToBlow(GameTestHelper helper)
    {
        comesUpToBlow(helper, "amazon_river_dolphin", 200.0);
    }

    private static void comesUpToBlow(GameTestHelper helper, String species, double length)
    {
        fill(helper);
        WildAnimal whale = add(helper.getLevel(), species(species), helper.absoluteVec(new Vec3(10.5, 2.2, 5.5)), length);
        whale.runOutOfAir();
        double surface = helper.absoluteVec(new Vec3(0.0, 5.8, 0.0)).y;
        double[] highest = {Double.NEGATIVE_INFINITY};
        helper.onEachTick(() -> highest[0] = Math.max(highest[0], whale.blowhole().y));
        helper.succeedWhen(() ->
        {
            helper.assertTrue(!whale.needsAir(), "It has not breathed; its blowhole came up to " + (highest[0] - surface) + " blocks from the surface");
            helper.assertTrue(highest[0] > surface - 0.1 && whale.isInWater(), "It breathed under water, or has left it");
        });
    }

    // ---- venom

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void venomousFishPrickWhoTouchesThem(GameTestHelper helper)
    {
        fill(helper);
        Vec3 place = helper.absoluteVec(new Vec3(10.5, 2.5, 10.5));
        ServerPlayer player = player(helper, place.add(0.0, 0.0, 6.0));
        player.getAbilities().invulnerable = false;
        // Nothing hurts a player in the first three seconds.
        helper.runAfterDelay(80, () ->
        {
            boolean beside = isPoisoned(helper, player, "red_lionfish", place, place.add(0.0, 0.0, 0.8), null);
            boolean touched = isPoisoned(helper, player, "red_lionfish", place, place, null);
            boolean steppedOn = isPoisoned(helper, player, "red_scorpionfish", place, place, null);
            boolean harmless = isPoisoned(helper, player, "european_perch", place, place, null);
            boolean slain = isPoisoned(helper, player, "red_lionfish", place, place.add(0.0, 0.0, 2.0), new ItemStack(Items.IRON_SWORD));
            boolean punched = isPoisoned(helper, player, "red_lionfish", place, place.add(0.0, 0.0, 2.0), ItemStack.EMPTY);
            float health = player.getHealth();
            player.discard();
            helper.assertTrue(!beside, "Its spines reach too far");
            helper.assertTrue(touched, "It can be touched");
            helper.assertTrue(steppedOn, "A scorpionfish can be stepped on");
            helper.assertTrue(!harmless, "A perch is venomous");
            helper.assertTrue(!slain, "The spines reach along a sword");
            helper.assertTrue(punched, "It can be punched with a bare hand");
            helper.assertTrue(health == player.getMaxHealth() - 3.0F, "Three pricks left a health of " + health);
            helper.succeed();
        });
    }

    /** Whoever walks over the bottom has the feet at its level, and not above it. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void spinesOnTheBottomHurtWhoWalksOverThem(GameTestHelper helper)
    {
        fill(helper);
        Vec3 place = helper.absoluteVec(new Vec3(10.5, 2.0, 10.5));
        ServerPlayer player = player(helper, place.add(0.0, 0.0, 6.0));
        player.getAbilities().invulnerable = false;
        // Nothing hurts a player in the first three seconds.
        helper.runAfterDelay(80, () ->
        {
            boolean starfish = isPoisoned(helper, player, "crown_of_thorns_starfish", place, place, null);
            player.setHealth(player.getMaxHealth());
            boolean beside = isPoisoned(helper, player, "purple_sea_urchin", place, place.add(0.0, 0.0, 1.0), null) || player.getHealth() < player.getMaxHealth();
            boolean poisoned = isPoisoned(helper, player, "purple_sea_urchin", place, place, null);
            float barefoot = player.getMaxHealth() - player.getHealth();
            player.setHealth(player.getMaxHealth());
            player.setItemSlot(EquipmentSlot.FEET, new ItemStack(Items.LEATHER_BOOTS));
            isPoisoned(helper, player, "purple_sea_urchin", place, place, null);
            float shod = player.getMaxHealth() - player.getHealth();
            // Or the leather would soften the next prick a little.
            player.setItemSlot(EquipmentSlot.FEET, ItemStack.EMPTY);
            isPoisoned(helper, player, "purple_sea_urchin", place, place.add(0.0, 0.0, 1.0), ItemStack.EMPTY);
            float punched = player.getMaxHealth() - player.getHealth();
            player.discard();
            helper.assertTrue(starfish, "A crown-of-thorns can be stepped on");
            helper.assertTrue(!beside, "The spines of an urchin reach too far");
            helper.assertTrue(!poisoned, "An urchin is venomous");
            helper.assertTrue(barefoot == (float) WildlifeConfig.urchinSpines(), "Stepping on an urchin took " + barefoot);
            helper.assertTrue(shod == 0.0F, "Boots do not keep the spines out");
            helper.assertTrue(punched == (float) WildlifeConfig.urchinSpines(), "Punching an urchin took " + punched);
            helper.succeed();
        });
    }

    /** It creeps too slowly to flee, so it hides in its shell. A cone snail stings from any side. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 300)
    public static void aSnailWithdrawsAndAConeSnailStings(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal whelk = add(helper.getLevel(), species("common_whelk"), helper.absoluteVec(new Vec3(4.5, 2.0, 4.5)), 8.0);
        boolean[] withdrew = new boolean[1];
        helper.onEachTick(() -> withdrew[0] |= whelk.posture() == Posture.WITHDRAWN);
        whelk.startle(whelk.position().add(1.0, 0.0, 0.0));
        Vec3 place = helper.absoluteVec(new Vec3(10.5, 2.0, 10.5));
        ServerPlayer player = player(helper, place.add(0.0, 0.0, 6.0));
        player.getAbilities().invulnerable = false;
        // Nothing hurts a player in the first three seconds.
        helper.runAfterDelay(80, () ->
        {
            Vec3 beside = place.add(0.0, 0.0, 0.32);
            boolean stung = isPoisoned(helper, player, "geographic_cone_snail", place, beside, null);
            boolean harmless = isPoisoned(helper, player, "queen_conch", place, beside, null);
            player.discard();
            helper.assertTrue(withdrew[0], "The whelk is " + whelk.posture());
            helper.assertTrue(stung, "The cone snail can be touched");
            helper.assertTrue(!harmless, "A conch is venomous");
            helper.succeed();
        });
    }

    /** Each by what it does to a player among its tentacles, well below the bell. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void jellyfishStingAsBadlyAsTheyReallyDo(GameTestHelper helper)
    {
        fill(helper);
        Vec3 bell = helper.absoluteVec(new Vec3(10.5, 4.6, 10.5));
        Vec3 below = bell.add(0.0, -2.2, 0.0);
        ServerPlayer player = player(helper, below.add(0.0, 0.0, 6.0));
        player.getAbilities().invulnerable = false;
        helper.runAfterDelay(80, () ->
        {
            float harmless = harm(helper, player, "moon_jellyfish", bell, bell);
            boolean unhurt = player.getActiveEffects().isEmpty();
            float mild = harm(helper, player, "barrel_jellyfish", bell, bell);
            boolean onlyStung = player.getActiveEffects().isEmpty();
            float painful = harm(helper, player, "mauve_stinger", bell, bell);
            boolean poisoned = player.removeEffect(MobEffects.POISON) && player.getActiveEffects().isEmpty();
            float severe = harm(helper, player, "lions_mane_jellyfish", bell, below);
            boolean ill = player.removeEffect(MobEffects.POISON) && player.removeEffect(MobEffects.WEAKNESS);
            player.removeAllEffects();
            float beside = harm(helper, player, "australian_box_jellyfish", bell, below.add(0.0, 0.0, 1.5));
            float deadly = harm(helper, player, "australian_box_jellyfish", bell, below);
            boolean dying = player.removeEffect(MobEffects.WITHER);
            player.discard();
            // The game itself halves what is above one heart where it is easy, as the test world of Forge is.
            boolean easy = helper.getLevel().getDifficulty() == Difficulty.EASY;
            helper.assertTrue(harmless == 0.0F && unhurt, "A moon jellyfish hurts");
            helper.assertTrue(mild == 1.0F && onlyStung, "A barrel jellyfish took " + mild);
            helper.assertTrue(painful == 1.0F && poisoned, "A mauve stinger took " + painful);
            helper.assertTrue(severe == (easy ? 2.5F : 3.0F) && ill, "A lion's mane took " + severe);
            helper.assertTrue(beside == 0.0F, "Tentacles reach too far to the side");
            helper.assertTrue(deadly == (easy ? 4.0F : 6.0F) && dying, "A box jellyfish took " + deadly);
            helper.succeed();
        });
    }

    /** What a few moments at this place cost a player in health. */
    private static float harm(GameTestHelper helper, ServerPlayer player, String id, Vec3 place, Vec3 where)
    {
        WildSpecies species = species(id);
        WildAnimal jellyfish = add(helper.getLevel(), species, place, species.biology().typicalLength());
        jellyfish.setNoAi(true);
        player.setPos(where);
        player.setDeltaMovement(Vec3.ZERO);
        player.invulnerableTime = 0;
        player.setHealth(player.getMaxHealth());
        // It feels for players every few ticks only, and goes by its age, which the level would raise.
        for (int i = 0; i < 4; i++)
        {
            jellyfish.tickCount++;
            jellyfish.tick();
        }
        jellyfish.discard();
        return player.getMaxHealth() - player.getHealth();
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 400)
    public static void aManOfWarFloatsAndOtherJellyfishDoNot(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        WildAnimal floating = add(level, species("portuguese_man_o_war"), helper.absoluteVec(new Vec3(6.5, 4.0, 6.5)), 20.0);
        WildAnimal drifting = add(level, species("moon_jellyfish"), helper.absoluteVec(new Vec3(14.5, 4.0, 14.5)), 20.0);
        BlockPos top = helper.absolutePos(new BlockPos(6, WATER, 6));
        // The water does not fill its uppermost block.
        double surface = top.getY() + level.getFluidState(top).getHeight(level, top);
        helper.succeedWhen(() ->
        {
            helper.assertTrue(helper.getTick() > 150, "Not yet");
            helper.assertTrue(level.getFluidState(top.above()).isEmpty(), "That is not the surface");
            helper.assertTrue(floating.getY() < surface && floating.getY() + floating.getBbHeight() > surface, "The float lies at " + (floating.getY() - surface) + " from the surface");
            helper.assertTrue(drifting.isInWater() && drifting.getY() + drifting.getBbHeight() < surface, "The bell has come out of the water");
        });
    }

    /** Whether one moment at this place poisons the player, who strikes the fish if there is something to do it with. */
    private static boolean isPoisoned(GameTestHelper helper, ServerPlayer player, String species, Vec3 place, Vec3 where, @Nullable ItemStack weapon)
    {
        WildAnimal fish = add(helper.getLevel(), species(species), place, 25.0);
        fish.setNoAi(true);
        player.setPos(where);
        // Or the push of the last prick would carry the player away from this fish.
        player.setDeltaMovement(Vec3.ZERO);
        player.invulnerableTime = 0;
        player.setItemInHand(InteractionHand.MAIN_HAND, weapon == null ? ItemStack.EMPTY : weapon);
        // The server itself calls this only for players with a real connection.
        player.doTick();
        if (weapon != null)
            player.attack(fish);
        fish.discard();
        return player.removeEffect(MobEffects.POISON);
    }

    // ---- defence

    /** A diver who rushes at it, stays, and is bitten once. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 400)
    public static void aSharkWarnsBeforeItBites(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal shark = add(helper.getLevel(), species("grey_reef_shark"), helper.absoluteVec(new Vec3(5.5, 3.5, 10.5)), 140.0);
        shark.setSettled();
        ServerPlayer player = place(helper, TestPlayers.joinInSurvival(helper), helper.absoluteVec(new Vec3(17.5, 3.0, 10.5)));
        boolean[] warned = {false};
        helper.onEachTick(() ->
        {
            warned[0] |= shark.posture() == Posture.THREATENING;
            // Nothing hurts a player in the first three seconds.
            if (helper.getTick() < 80 || player.getHealth() < player.getMaxHealth())
                return;
            player.doTick();
            Vec3 way = shark.position().subtract(player.position());
            if (way.length() > 1.5)
                player.setPos(player.position().add(way.normalize().scale(0.3)));
        });
        helper.succeedWhen(() ->
        {
            float lost = player.getMaxHealth() - player.getHealth();
            helper.assertTrue(warned[0] && lost > 0.0F, "Warned: " + warned[0] + ", hearts lost: " + lost);
            helper.assertTrue(shark.threat() != null, "It does not flee");
            player.discard();
        });
    }

    /** Hit twice within a second, it bites back once. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 300)
    public static void aMorayBitesBackOnce(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal moray = add(helper.getLevel(), species("mediterranean_moray"), helper.absoluteVec(new Vec3(10.5, 2.5, 10.5)), 150.0);
        ServerPlayer player = place(helper, TestPlayers.joinInSurvival(helper), helper.absoluteVec(new Vec3(10.5, 2.0, 12.0)));
        int[] bites = {0};
        float[] health = {player.getHealth()};
        helper.onEachTick(() ->
        {
            player.doTick();
            if (player.getHealth() < health[0])
                bites[0]++;
            health[0] = player.getHealth();
        });
        for (int delay : new int[]{80, 95})
            helper.runAfterDelay(delay, () -> moray.hurt(player.damageSources().playerAttack(player), 0.5F));
        helper.runAfterDelay(160, () ->
        {
            player.discard();
            helper.assertTrue(bites[0] == 1, "It bit " + bites[0] + " times");
            helper.succeed();
        });
    }

    /** Its venom is in its teeth and not on its skin, so that a blow with the bare hand does no harm by itself. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 300)
    public static void aSeaSnakePoisonsWithItsBiteAlone(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = place(helper, TestPlayers.joinInSurvival(helper), helper.absoluteVec(new Vec3(10.5, 2.0, 12.0)));
        helper.onEachTick(player::doTick);
        helper.runAfterDelay(80, () ->
        {
            // Only now, for one that has a player beside it for long feels cornered and bites first.
            WildAnimal snake = add(helper.getLevel(), species("yellow_bellied_sea_snake"), helper.absoluteVec(new Vec3(10.5, 2.5, 10.5)), 90.0);
            snake.hurt(player.damageSources().playerAttack(player), 0.5F);
            helper.assertTrue(player.getActiveEffects().isEmpty(), "Its skin is venomous");
            helper.succeedWhen(() ->
            {
                helper.assertTrue(player.hasEffect(MobEffects.POISON) && player.hasEffect(MobEffects.WEAKNESS), "It has not bitten");
                player.discard();
            });
        });
    }

    /** A sword does not help, being out of the water does. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void anElectricEelShocksWhoStrikesIt(GameTestHelper helper)
    {
        fill(helper);
        Vec3 place = helper.absoluteVec(new Vec3(10.5, 3.5, 10.5));
        ServerPlayer player = place(helper, TestPlayers.joinInSurvival(helper), place.add(2.0, 0.0, 0.0));
        // Nothing hurts a player in the first three seconds, which only pass while it is ticked.
        helper.onEachTick(player::doTick);
        helper.runAfterDelay(80, () ->
        {
            float byPerch = shockOf(helper, player, "european_perch", place, 30.0);
            float byEel = shockOf(helper, player, "electric_eel", place, 120.0);
            boolean cramped = player.hasEffect(MobEffects.MOVEMENT_SLOWDOWN);
            player.setPos(place.add(2.0, 3.5, 0.0));
            player.baseTick();
            player.invulnerableTime = 0;
            float fromLand = shockOf(helper, player, "electric_eel", place, 120.0);
            player.discard();
            helper.assertTrue(byPerch == 0.0F, "A perch gives shocks");
            helper.assertTrue(byEel > 0.0F && cramped, "The shock cost " + byEel + ", cramped: " + cramped);
            helper.assertTrue(fromLand == 0.0F, "It shocks somebody on land");
            helper.succeed();
        });
    }

    /** What a player loses who strikes this animal once. */
    private static float shockOf(GameTestHelper helper, ServerPlayer player, String id, Vec3 place, double length)
    {
        WildAnimal animal = add(helper.getLevel(), species(id), place, length);
        animal.baseTick();
        float before = player.getHealth();
        animal.hurt(player.damageSources().playerAttack(player), 0.5F);
        animal.discard();
        return before - player.getHealth();
    }

    // ---- diving

    /** Both circle it at the same distance. Only the second is in a hurry. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.diving_shyness", timeoutTicks = 200)
    public static void aCalmDiverComesCloserThanOneInAHurry(GameTestHelper helper)
    {
        fill(helper);
        Vec3 middle = helper.absoluteVec(new Vec3(10.5, 3.0, 10.5));
        WildAnimal perch = add(helper.getLevel(), species("european_perch"), middle, 30.0);
        perch.setSettled();
        ServerPlayer player = place(helper, TestPlayers.joinInSurvival(helper), middle.add(DIVER_DISTANCE, 0.0, 0.0));
        double[] angle = {0.0};
        helper.onEachTick(() ->
        {
            boolean calm = helper.getTick() <= CALM_TICKS;
            helper.assertTrue(!calm || perch.threat() == null, "It fled from a calm diver");
            // Once it flees, all is seen.
            if (perch.threat() != null)
                return;
            // Notices that it is in the water.
            player.doTick();
            perch.setPos(middle);
            angle[0] += (calm ? 1.5 : 4.5) / 20.0 / DIVER_DISTANCE;
            player.setPos(middle.add(DIVER_DISTANCE * Math.cos(angle[0]), 0.0, DIVER_DISTANCE * Math.sin(angle[0])));
        });
        helper.succeedWhen(() ->
        {
            helper.assertTrue(helper.getTick() > CALM_TICKS && perch.threat() != null, "It let one in a hurry come as close");
            player.discard();
        });
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.diving_air", timeoutTicks = 500)
    public static void aDiverBreathesFromTheTankUntilItIsEmpty(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = place(helper, TestPlayers.joinInSurvival(helper), helper.absoluteVec(new Vec3(10.5, 2.0, 10.5)));
        ItemStack tank = new ItemStack(WildlifeItems.DIVING_TANK.get());
        player.setItemSlot(EquipmentSlot.CHEST, tank);
        // For two breaths at rest, in shallow water.
        int air = 150;
        DivingTankItem.setAir(tank, air);
        boolean[] breathed = {false};
        helper.onEachTick(() ->
        {
            player.doTick();
            int left = DivingTankItem.air(tank);
            helper.assertTrue(left == 0 || player.getAirSupply() == player.getMaxAirSupply(), "Held its breath with air in the tank");
            breathed[0] |= left > 0 && left < air;
        });
        helper.succeedWhen(() ->
        {
            helper.assertTrue(breathed[0] && DivingTankItem.air(tank) == 0, "Air left in the tank: " + DivingTankItem.air(tank));
            helper.assertTrue(player.getAirSupply() < player.getMaxAirSupply() - 20, "Breathes from an empty tank");
            player.discard();
        });
    }

    /** From half full, on land. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.diving_pump", timeoutTicks = 300)
    public static void aHandPumpFillsTheTankOnTheBack(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = place(helper, TestPlayers.joinInSurvival(helper), helper.absoluteVec(new Vec3(10.5, WATER + 2.0, 10.5)));
        ItemStack tank = new ItemStack(WildlifeItems.DIVING_TANK.get());
        DivingTankItem.setAir(tank, DivingRules.FULL / 2);
        player.setItemSlot(EquipmentSlot.CHEST, tank);
        ItemStack pump = new ItemStack(WildlifeItems.HAND_PUMP.get());
        player.setItemInHand(InteractionHand.MAIN_HAND, pump);
        pump.use(helper.getLevel(), player, InteractionHand.MAIN_HAND);
        helper.assertTrue(player.isUsingItem(), "It does not pump");
        helper.onEachTick(player::doTick);
        helper.succeedWhen(() ->
        {
            helper.assertTrue(DivingTankItem.air(tank) == DivingRules.FULL && !player.isUsingItem(), "Air in the tank: " + DivingTankItem.air(tank));
            helper.assertTrue(helper.getTick() > 80, "It was full after " + helper.getTick() + " ticks");
            player.discard();
        });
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
        List<WildAnimal> fish = new ArrayList<>();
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
            // Not every fish cares for a bait and not every bite is a fish, so there have to be many tries.
            hook.timeUntilLured = Math.min(hook.timeUntilLured, LONGEST_WAIT_FOR_A_BITE);
            Bait bait = Angling.of(hook);
            if (bait == null || hook.nibble <= 0 || fish.stream().noneMatch(bait::isBiter))
                return;
            hook.retrieve(player.getMainHandItem());
            player.discard();
        });
        helper.succeedWhen(() ->
        {
            helper.assertTrue(hook.isRemoved(), "Nothing has bitten");
            helper.assertTrue(fish.stream().filter(WildAnimal::isAlive).count() == amount - 1, "The wrong number of fish is left");
            List<ItemStack> caught = level.getEntitiesOfClass(ItemEntity.class, bounds(helper).inflate(8.0)).stream().map(ItemEntity::getItem).toList();
            helper.assertTrue(caught.stream().anyMatch(stack -> WildlifeItems.speciesOf(stack) == species(id) && StackData.length(stack) == (int) length), "The rod brought " + caught);
            Journal.Entry entry = FieldGuide.journalOf(player).entry(id);
            helper.assertTrue(entry != null && entry.longest() == (int) length && TestPlayers.hasAdvancement(player, "at_the_bait"), "The guide knows of " + entry);
        });
    }

    // ---- ways of life

    /** It appears somewhere in the water, and nothing but its own behaviour brings it down. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 3000)
    public static void aScorpionfishLiesOnTheBottom(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal fish = add(helper.getLevel(), species("red_scorpionfish"), helper.absoluteVec(new Vec3(10.5, 4.5, 10.5)), 30.0);
        double bottom = helper.absoluteVec(new Vec3(0.0, 2.0, 0.0)).y;
        List<Vec3> places = new ArrayList<>();
        helper.onEachTick(() -> places.add(fish.position()));
        helper.succeedWhen(() ->
        {
            helper.assertTrue(fish.getY() - bottom < 0.02, "It is " + (fish.getY() - bottom) + " blocks above the bottom");
            helper.assertTrue(places.size() > 60 && places.get(places.size() - 60).distanceTo(fish.position()) < 0.01, "It does not lie still");
        });
    }

    /** On two patches of clay, the only ground here that they can dig in. Sand would fall out of the tank. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.burrows", timeoutTicks = 2400)
    public static void gardenEelsWithdrawFromPlayers(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        level.setDayTime(NOON);
        level.updateSkyBrightness();
        // So small that a player in the middle is near all of the colony, and so far apart that each keeps to its own.
        for (int x = 0; x < 5; x++)
        {
            for (int z = 8; z <= 12; z++)
            {
                helper.setBlock(new BlockPos(3 + x, 1, z), Blocks.CLAY);
                helper.setBlock(new BlockPos(13 + x, 1, z), Blocks.CLAY);
            }
        }
        double ground = helper.absoluteVec(new Vec3(0.0, 2.0, 0.0)).y;
        List<WildAnimal> colony = new ArrayList<>();
        for (int i = 0; i < 5; i++)
            colony.add(add(level, species("spotted_garden_eel"), helper.absoluteVec(new Vec3(3.5 + i, 3.5, 10.5)), 35.0));
        WildAnimal ribbon = add(level, species("ribbon_eel"), helper.absoluteVec(new Vec3(15.5, 3.5, 10.5)), 90.0);
        ServerPlayer[] player = new ServerPlayer[1];
        helper.startSequence().thenWaitUntil(() ->
        {
            for (WildAnimal eel : colony)
                helper.assertTrue(eel.posture() == Posture.PEERING && Math.abs(eel.getY() - ground) < 0.01,
                    "A garden eel is " + eel.posture() + ", " + (eel.getY() - ground) + " blocks above the clay");
            helper.assertTrue(ribbon.posture() == Posture.PEERING, "The ribbon eel is " + ribbon.posture());
        }).thenExecute(() ->
        {
            // Nothing is afraid of a player in creative mode, as the others are.
            player[0] = place(helper, TestPlayers.joinInSurvival(helper), helper.absoluteVec(new Vec3(5.5, 2.5, 10.5)));
        }).thenWaitUntil(() ->
        {
            for (WildAnimal eel : colony)
                helper.assertTrue(eel.isHidden() && !eel.isPickable(), "A garden eel does not mind the player " + eel.distanceTo(player[0]) + " blocks away");
            helper.assertTrue(ribbon.posture() == Posture.PEERING, "The ribbon eel fears a player far away");
        }).thenExecute(() -> player[0].discard()).thenWaitUntil(() ->
        {
            for (WildAnimal eel : colony)
                helper.assertTrue(eel.posture() == Posture.PEERING, "A garden eel does not come out again");
        }).thenExecute(() -> ribbon.hurt(level.damageSources().generic(), 0.5F)).thenWaitUntil(() -> helper.assertTrue(ribbon.isHidden(), "The ribbon eel does not withdraw when hurt")).thenSucceed();
    }

    /** It breathes by swimming, and a diver who stays calm does not drive it away. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 500)
    public static void aBullSharkNeverStopsAndPassesADiver(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal shark = add(helper.getLevel(), species("bull_shark"), helper.absoluteVec(new Vec3(5.5, 3.0, 10.5)), 200.0);
        // A kept one would take the basin for a tank.
        shark.setSettled();
        ServerPlayer player = place(helper, TestPlayers.joinInSurvival(helper), helper.absoluteVec(new Vec3(10.5, 2.5, 10.5)));
        double wayInTwoSeconds = 0.3 * shark.biology().cruiseSpeed() * 2.0 * 2.0;
        List<Vec3> places = new ArrayList<>();
        helper.onEachTick(() ->
        {
            places.add(shark.position());
            int last = places.size() - 1;
            // All of its way, for a tight bend before a wall ends close to where it began.
            if (last > 100)
                helper.assertTrue(IntStream.range(last - 40, last).mapToDouble(i -> places.get(i).distanceTo(places.get(i + 1))).sum() > wayInTwoSeconds, "It stands still after " + last + " ticks");
            helper.assertTrue(shark.threat() == null && shark.posture() == Posture.FREE, "It minds a diver who does nothing");
        });
        helper.runAfterDelay(400, () ->
        {
            helper.assertTrue(player.getHealth() == player.getMaxHealth(), "It has bitten");
            player.discard();
            helper.succeed();
        });
    }

    /** The fall is two blocks high, and not every leap is high enough. Kept ones do it too, as somebody has built it for them. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void salmonLeapUpAWaterfall(GameTestHelper helper)
    {
        fill(helper);
        waterfall(helper);
        List<WildAnimal> salmon = new ArrayList<>();
        for (int i = 0; i < 4; i++)
            salmon.add(add(helper.getLevel(), species("sockeye_salmon"), helper.absoluteVec(new Vec3(6.5 + i, 4.5, 10.5)), 56.0));
        double edge = helper.absoluteVec(new Vec3(0.0, WATER + 2.0, 0.0)).y;
        Set<WildAnimal> leapt = new HashSet<>();
        helper.onEachTick(() -> salmon.stream().filter(fish -> fish.posture() == Posture.LEAPING).forEach(leapt::add));
        helper.succeedWhen(() ->
        {
            helper.assertTrue(!leapt.isEmpty(), "None leaps");
            helper.assertTrue(leapt.stream().anyMatch(fish -> fish.getY() > edge - 0.1 && fish.isInWater() && fish.posture() != Posture.LEAPING), "None gets up");
            helper.assertTrue(salmon.stream().allMatch(fish -> fish.getHealth() == fish.getMaxHealth()), "One is hurt");
        });
    }

    /** A pool two blocks above the water, which runs over in one place. */
    private static void waterfall(GameTestHelper helper)
    {
        for (int x = 12; x <= 18; x++)
        {
            for (int z = 8; z <= 12; z++)
            {
                helper.setBlock(new BlockPos(x, WATER + 1, z), Blocks.GLASS);
                boolean isPool = x < 18 && z > 8 && z < 12 && (x > 12 || z == 10);
                helper.setBlock(new BlockPos(x, WATER + 2, z), isPool ? Blocks.WATER : Blocks.GLASS);
            }
        }
    }

    /**
     * They hold on to the rock behind the falling water, where no leap would get them up. The cave fish would take minutes for all of it. They may
     * look for a fall late, hence the long time; it ends as soon as both are up.
     */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 4800)
    public static void smallFishClimbUpAWaterfall(GameTestHelper helper)
    {
        fill(helper);
        waterfall(helper);
        // They start under water, so the rock has to go on below the surface.
        for (int y = 2; y <= WATER; y++)
            helper.setBlock(new BlockPos(12, y, 10), Blocks.STONE);
        List<WildAnimal> climbers = List.of(add(helper.getLevel(), species("sirajo_goby"), helper.absoluteVec(new Vec3(10.5, 5.5, 10.5)), 11.0),
            add(helper.getLevel(), species("waterfall_climbing_cave_fish"), helper.absoluteVec(new Vec3(10.5, 5.5, 9.8)), 4.7));
        double edge = helper.absoluteVec(new Vec3(0.0, WATER + 2.0, 0.0)).y;
        Set<WildAnimal> climbed = new HashSet<>();
        Set<WildAnimal> arrived = new HashSet<>();
        helper.onEachTick(() -> climbers.forEach(fish ->
        {
            fish.setNoActionTime(0);
            if (fish.posture() == Posture.CLIMBING && fish.getY() > edge - 1.3)
                climbed.add(fish);
            else if (climbed.contains(fish) && fish.getY() > edge - 0.1 && fish.isInWater())
                arrived.add(fish);
        }));
        helper.succeedWhen(() -> climbers.forEach(fish -> helper.assertTrue((fish == climbers.get(0) ? arrived : climbed).contains(fish) && fish.getHealth() == fish.getMaxHealth(),
            fish.species().id() + (climbed.contains(fish) ? " has climbed" : " has not climbed") + " and is at " + helper.relativeVec(fish.position()) + " with " + fish.getHealth())));
    }

    /** Out of the water, but not onto the land: it holds on to the rock above the surface. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 1600)
    public static void aClingfishSitsOnTheRockUntilItIsFrightened(GameTestHelper helper)
    {
        fill(helper);
        for (int z = 6; z <= 14; z++)
            for (int y = 2; y <= WATER + 1; y++)
                helper.setBlock(new BlockPos(12, y, z), Blocks.STONE);
        WildFish fish = (WildFish) add(helper.getLevel(), species("chilean_clingfish"), helper.absoluteVec(new Vec3(10.5, WATER - 0.5, 10.5)), 16.0);
        // Its own goal waits for minutes before the first time.
        fish.goalSelector.addGoal(0, new RockGoal(fish, 0));
        int[] dry = {0};
        helper.onEachTick(() ->
        {
            fish.setNoActionTime(0);
            // Long enough to see that it neither slips nor suffocates.
            if (fish.posture() == Posture.CLIMBING && !fish.isInWater() && ++dry[0] == 400)
                fish.startle(fish.position().add(-1.0, 0.0, 0.0));
        });
        helper.succeedWhen(() -> helper.assertTrue(dry[0] >= 400 && fish.isInWater() && fish.getHealth() == fish.getMaxHealth(),
            "It was dry for " + dry[0] + " ticks and is at " + helper.relativeVec(fish.position()) + " with " + fish.getHealth()));
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 400)
    public static void aShysharkCurlsUpAndSwimsOn(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal shark = add(helper.getLevel(), species("puffadder_shyshark"), helper.absoluteVec(Vec3.atCenterOf(MIDDLE)), 50.0);
        helper.startSequence().thenIdle(20).thenExecute(() -> shark.hurt(helper.getLevel().damageSources().generic(), 0.5F))
            .thenWaitUntil(() -> helper.assertTrue(shark.posture() == Posture.CURLED, "It is " + shark.posture()))
            .thenWaitUntil(() -> helper.assertTrue(shark.posture() == Posture.FREE, "It stays curled up")).thenSucceed();
    }

    /** Of twelve, one that never leaps would need a chance of one in 4000. The oars are heard before anyone is close. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 200)
    public static void silverCarpLeapFromABoatAndFallBackIntoTheWater(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        Boat boat = new Boat(level, 0.0, 0.0, 0.0);
        boat.setPos(helper.absoluteVec(new Vec3(10.5, 5.6, 10.5)));
        level.addFreshEntity(boat);
        // Without someone in it, the boat draws its oars in at every tick. In creative mode the player alone frightens nobody.
        ServerPlayer rower = player(helper, boat.position());
        rower.startRiding(boat, true);
        boat.setPaddleState(true, true);
        List<WildAnimal> carps = new ArrayList<>();
        for (int i = 0; i < 12; i++)
            carps.add(add(level, species("silver_carp"), helper.absoluteVec(new Vec3(8.0 + i % 4 * 1.5, 4.5, 8.0 + i / 4 * 1.5)), 50.0));
        // Kept ones would take the basin for a tank, where none leaps.
        carps.forEach(WildAnimal::setSettled);
        double surface = helper.absoluteVec(new Vec3(0.0, 5.9, 0.0)).y;
        Set<WildAnimal> leapt = new HashSet<>();
        helper.onEachTick(() -> carps.stream().filter(fish -> fish.posture() == Posture.LEAPING && fish.getY() > surface + 0.2).forEach(leapt::add));
        helper.succeedWhen(() ->
        {
            helper.assertTrue(!leapt.isEmpty(), "None leaps");
            helper.assertTrue(leapt.stream().allMatch(fish -> fish.isInWater() && fish.posture() != Posture.LEAPING), "It has not come back into the water");
            helper.assertTrue(carps.stream().allMatch(fish -> fish.getHealth() == fish.getMaxHealth()), "One is hurt");
            rower.discard();
            boat.discard();
        });
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 600)
    public static void aPorcupinefishSwellsUpAndCalmsDown(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal fish = add(helper.getLevel(), species("longspine_porcupinefish"), helper.absoluteVec(Vec3.atCenterOf(MIDDLE)), 25.0);
        helper.runAfterDelay(20, () ->
        {
            double calm = fish.getBoundingBox().getYsize();
            fish.hurt(helper.getLevel().damageSources().generic(), 0.5F);
            helper.assertTrue(fish.posture() == Posture.INFLATED, "It is not afraid");
            helper.runAfterDelay(2, () -> helper.assertTrue(fish.getBoundingBox().getYsize() > 1.3 * calm, "It is no larger than before"));
            helper.runAfterDelay(200, () ->
            {
                helper.assertTrue(fish.posture() == Posture.FREE, "It has not calmed down");
                helper.succeed();
            });
        });
    }

    /** By night, for by day it keeps to its den. The time is that of the whole server, hence a batch of its own. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.night", timeoutTicks = 2400)
    public static void anOctopusCreepsAtNightAndInksWhenHurt(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        level.setDayTime(18000);
        level.updateSkyBrightness();
        WildFish octopus = (WildFish) add(level, species("common_octopus"), helper.absoluteVec(new Vec3(10.5, 3.5, 10.5)), 70.0);
        double bottom = helper.absoluteVec(new Vec3(0.0, 2.0, 0.0)).y;
        int[] ticks = new int[2];
        double[] way = new double[1];
        helper.onEachTick(() ->
        {
            // It appeared above the ground and has to sink first.
            if (helper.getTick() < 200 || way[0] > 3.0)
                return;
            ticks[0]++;
            if (octopus.getY() - bottom < 0.15)
                ticks[1]++;
            way[0] += Math.hypot(octopus.getX() - octopus.xOld, octopus.getZ() - octopus.zOld);
        });
        helper.succeedWhen(() ->
        {
            helper.assertTrue(way[0] > 3.0, "It crept only " + way[0] + " blocks");
            helper.assertTrue(ticks[1] > 0.9 * ticks[0], "It was on the bottom for " + ticks[1] + " of " + ticks[0] + " ticks");
            helper.assertTrue(octopus.hasInk(), "It has no ink");
            octopus.hurt(level.damageSources().generic(), 1.0F);
            helper.assertTrue(!octopus.hasInk() && octopus.threat() != null, "It neither inks nor flees");
            level.setDayTime(6000);
            level.updateSkyBrightness();
        });
    }

    /** On clay, as sand would fall out of the basin. It swims slowly, and up to a thousand ticks to a bed in a far corner. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.burrows", timeoutTicks = 2400)
    public static void aCuttlefishDigsItselfInByDayAndJetsAway(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        level.setDayTime(NOON);
        level.updateSkyBrightness();
        for (int x = 1; x < 20; x++)
            for (int z = 1; z < 20; z++)
                helper.setBlock(new BlockPos(x, 1, z), Blocks.CLAY);
        WildFish cuttlefish = (WildFish) add(level, species("common_cuttlefish"), helper.absoluteVec(new Vec3(10.5, 3.5, 10.5)), 18.0);
        helper.startSequence().thenWaitUntil(() -> helper.assertTrue(cuttlefish.posture() == Posture.BURIED, "It is " + cuttlefish.posture())).thenExecute(() ->
        {
            cuttlefish.hurt(level.damageSources().generic(), 0.5F);
            helper.assertTrue(cuttlefish.posture() == Posture.JETTING && !cuttlefish.hasInk(), "Hurt, it is " + cuttlefish.posture());
        }).thenWaitUntil(() -> helper.assertTrue(cuttlefish.posture() != Posture.JETTING, "It does not calm down")).thenSucceed();
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void aSeahorseHoldsOnToAPlant(GameTestHelper helper)
    {
        fill(helper);
        // Behind glass, for it needs a quarter of a minute for a block, and one that finds no plant at first swims elsewhere.
        for (int x = 8; x <= 12; x++)
        {
            for (int z = 8; z <= 12; z++)
            {
                boolean edge = x == 8 || x == 12 || z == 8 || z == 12;
                for (int y = 2; edge && y <= WATER; y++)
                    helper.setBlock(new BlockPos(x, y, z), Blocks.GLASS);
                if (edge)
                    continue;
                helper.setBlock(new BlockPos(x, 1, z), Blocks.CLAY);
                helper.setBlock(new BlockPos(x, 2, z), Blocks.SEAGRASS);
            }
        }
        WildAnimal seahorse = add(helper.getLevel(), species("long_snouted_seahorse"), helper.absoluteVec(new Vec3(10.5, 3.5, 10.5)), 14.0);
        helper.succeedWhen(() ->
        {
            helper.assertTrue(seahorse.posture() == Posture.HOLDING, "It is " + seahorse.posture());
            helper.assertTrue(helper.getLevel().getBlockState(seahorse.blockPosition()).is(Blocks.SEAGRASS), "It holds on to nothing");
        });
    }

    /** Up a wall of three blocks, out of the water and onto dry ground, with its side ahead. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 1200)
    public static void aCrabWalksAshoreSideways(GameTestHelper helper)
    {
        fill(helper);
        for (int x = 11; x <= 15; x++)
            for (int z = 8; z <= 12; z++)
                for (int y = 2; y <= WATER; y++)
                    helper.setBlock(new BlockPos(x, y, z), Blocks.STONE);
        WildAnimal crab = add(helper.getLevel(), species("shore_crab"), helper.absoluteVec(new Vec3(10.5, 2.0, 10.5)), 7.7);
        Vec3 land = helper.absoluteVec(new Vec3(12.5, WATER + 1.0, 10.5));
        // One that somebody keeps stays in its pond. One that came by itself is taken away if nobody is near.
        crab.setSettled();
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(4.5, WATER + 1.0, 4.5)));
        // Its own goals would send it elsewhere.
        crab.goalSelector.removeAllGoals(goal -> true);
        crab.goTo(land, crab.burst());
        helper.succeedWhen(() ->
        {
            helper.assertTrue(crab.isAlive() && crab.onGround() && !crab.isInWater() && crab.position().distanceTo(land) < 0.3, "It is at " + crab.position() + " and not at " + land);
            // The way led to the east.
            helper.assertTrue(Math.abs(Mth.cos(crab.getYRot() * Mth.DEG_TO_RAD)) > 0.95F, "It walked with its front ahead, turned to " + crab.getYRot());
            player.discard();
        });
    }

    /** Only a hunter that eats crabs at all takes one, and it is not too large for a hunter that swallows fish of its weight. Several hunt, for one alone may miss too often. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void aSeabassCatchesACrab(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        WildAnimal crab = add(level, species("shore_crab"), helper.absoluteVec(new Vec3(10.5, 2.0, 10.5)), 5.0);
        List<WildAnimal> seabass = new ArrayList<>();
        for (double z : new double[]{4.5, 8.5, 12.5, 16.5})
            seabass.add(add(level, species("european_seabass"), helper.absoluteVec(new Vec3(7.5, 3.0, z)), 70.0));
        helper.assertTrue(!species("salema").eats(45.0, species("shore_crab"), 5.0), "A salema hunts crabs");
        helper.onEachTick(() ->
        {
            crab.setNoActionTime(0);
            seabass.forEach(fish -> fish.setNoActionTime(0));
        });
        helper.succeedWhen(
            () -> helper.assertTrue(!crab.isAlive() && seabass.stream().mapToInt(WildAnimal::catches).sum() == 1, "They struck " + seabass.stream().mapToInt(WildAnimal::strikes).sum() + " times"));
    }

    /** In a small sea it has to turn, aim and stop with its whole length, and stuns before it takes. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 4800)
    public static void anOrcaCatchesHerring(GameTestHelper helper)
    {
        catchesHerring(helper, "orca", 450.0);
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 4800)
    public static void aDolphinCatchesHerring(GameTestHelper helper)
    {
        catchesHerring(helper, "bottlenose_dolphin", 250.0);
    }

    /** One strike in three misses, and it rests after each. There is time for enough of them that it does not miss with all. */
    private static void catchesHerring(GameTestHelper helper, String hunter, double length)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        WildAnimal whale = add(level, species(hunter), helper.absoluteVec(new Vec3(5.5, 3.0, 10.5)), length);
        whale.breathe();
        for (int i = 0; i < 6; i++)
            add(level, species("atlantic_herring"), helper.absoluteVec(new Vec3(14.5, 3.5, 8.0 + i)), 30.0);
        helper.onEachTick(() -> level.getEntitiesOfClass(WildAnimal.class, bounds(helper)).forEach(fish -> fish.setNoActionTime(0)));
        helper.succeedWhen(() -> helper.assertTrue(whale.catches() > 0, "It has caught nothing after " + whale.strikes() + " strikes"));
    }

    /** Jellyfish drift and never flee, but only what lives on them takes them. Squid are for sperm whales, which leave fish alone. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void aLeatherbackCatchesAJellyfish(GameTestHelper helper)
    {
        WildSpecies leatherback = species("leatherback_turtle");
        WildSpecies whale = species("sperm_whale");
        helper.assertTrue(!leatherback.eats(150.0, species("atlantic_herring"), 30.0), "A leatherback hunts fish");
        helper.assertTrue(!leatherback.eats(150.0, species("blue_sea_dragon"), 4.5), "A leatherback eats sea slugs");
        helper.assertTrue(!species("european_seabass").eats(70.0, species("moon_jellyfish"), 10.0), "A seabass eats jellyfish");
        helper.assertTrue(whale.eats(1100.0, species("giant_squid"), 170.0) && whale.eats(1100.0, species("colossal_squid"), 200.0), "A sperm whale leaves the great squids alone");
        helper.assertTrue(!whale.eats(1100.0, species("atlantic_bluefin_tuna"), 200.0), "A sperm whale hunts tuna");
        fill(helper);
        ServerLevel level = helper.getLevel();
        WildAnimal turtle = add(level, leatherback, helper.absoluteVec(new Vec3(5.5, 3.0, 10.5)), 110.0);
        turtle.breathe();
        for (int i = 0; i < 6; i++)
            add(level, species("moon_jellyfish"), helper.absoluteVec(new Vec3(14.5, 3.5, 8.0 + i)), 20.0);
        helper.onEachTick(() -> level.getEntitiesOfClass(WildAnimal.class, bounds(helper)).forEach(animal -> animal.setNoActionTime(0)));
        helper.succeedWhen(() -> helper.assertTrue(turtle.catches() > 0, "It has caught nothing after " + turtle.strikes() + " strikes"));
    }

    /** From leaves two blocks above the water, by day. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void anArcherfishShootsInsectsOffLeaves(GameTestHelper helper)
    {
        fill(helper);
        helper.getLevel().setDayTime(NOON);
        BlockPos from = new BlockPos(1, WATER + 1, 1);
        BlockPos to = new BlockPos(WIDTH - 2, WATER + 1, WIDTH - 2);
        BlockPos.betweenClosed(from, to).forEach(pos -> helper.setBlock(pos, Blocks.AIR));
        BlockPos.betweenClosed(from.above(), to.above()).forEach(pos -> helper.setBlock(pos, Blocks.OAK_LEAVES.defaultBlockState().setValue(LeavesBlock.PERSISTENT, true)));
        WildAnimal fish = add(helper.getLevel(), species("banded_archerfish"), helper.absoluteVec(new Vec3(10.5, 5.0, 10.5)), 18.0);
        helper.onEachTick(() -> fish.setNoActionTime(0));
        helper.succeedWhen(() ->
        {
            helper.assertTrue(fish.catches() > 0, "It has hit nothing with " + fish.strikes() + " shots");
            BlockPos.betweenClosed(from.above(), to.above()).forEach(pos -> helper.setBlock(pos, Blocks.AIR));
        });
    }

    /** Even a hungry pike, which would eat any other fish of that size. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void aCleanerWrasseCleansAPike(GameTestHelper helper)
    {
        fill(helper);
        helper.getLevel().setDayTime(NOON);
        WildAnimal cleaner = add(helper.getLevel(), species("bluestreak_cleaner_wrasse"), helper.absoluteVec(new Vec3(10.5, 3.0, 10.5)), 10.0);
        WildFish pike = (WildFish) add(helper.getLevel(), species("northern_pike"), helper.absoluteVec(new Vec3(14.5, 3.5, 10.5)), 60.0);
        helper.onEachTick(() ->
        {
            cleaner.setNoActionTime(0);
            pike.setNoActionTime(0);
        });
        helper.succeedWhen(() -> helper.assertTrue(cleaner.isAlive() && pike.isClean(), "The cleaner lives: " + cleaner.isAlive() + ", the pike has come: " + (pike.cleaner() != null)));
    }

    /** Of two starfish it takes the one of its own reefs, though the other is nearer. It has no other goals, for by day it would rest. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void aHarlequinShrimpFeedsOnAStarfish(GameTestHelper helper)
    {
        fill(helper);
        WildFish shrimp = (WildFish) add(helper.getLevel(), species("harlequin_shrimp"), helper.absoluteVec(new Vec3(10.5, 2.0, 10.5)), 4.0);
        WildAnimal own = add(helper.getLevel(), species("crown_of_thorns_starfish"), helper.absoluteVec(new Vec3(11.1, 2.0, 10.5)), 30.0);
        WildAnimal strange = add(helper.getLevel(), species("red_starfish"), helper.absoluteVec(new Vec3(10.2, 2.0, 10.5)), 15.0);
        for (WildAnimal animal : List.of(shrimp, own, strange))
            animal.goalSelector.removeAllGoals(goal -> true);
        shrimp.goalSelector.addGoal(3, new StarfishGoal(shrimp));
        helper.onEachTick(() -> shrimp.setNoActionTime(0));
        helper.succeedWhen(() ->
        {
            helper.assertTrue(!shrimp.isHungry(), "The shrimp is " + shrimp.distanceTo(own) + " blocks away");
            helper.assertTrue(own.isAlive() && own.getHealth() < own.getMaxHealth(), "The starfish has " + own.getHealth() + " of " + own.getMaxHealth());
            helper.assertTrue(strange.getHealth() == strange.getMaxHealth(), "It fed on a starfish of another sea");
        });
    }

    /** One no longer than its shell is a single meal. It creeps so slowly that it starts beside it. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void aTritonsTrumpetEatsAStarfish(GameTestHelper helper)
    {
        fill(helper);
        WildAnimal triton = add(helper.getLevel(), species("tritons_trumpet"), helper.absoluteVec(new Vec3(10.5, 2.0, 10.5)), 33.0);
        WildAnimal starfish = add(helper.getLevel(), species("crown_of_thorns_starfish"), helper.absoluteVec(new Vec3(11.1, 2.0, 10.5)), 30.0);
        starfish.goalSelector.removeAllGoals(goal -> true);
        triton.fill(0);
        helper.onEachTick(() -> triton.setNoActionTime(0));
        helper.succeedWhen(() -> helper.assertTrue(!starfish.isAlive() && !triton.isHungry(), "The triton is " + triton.distanceTo(starfish) + " blocks away"));
    }

    /** It finds the shark by itself and is carried by it. The shark is one that never rests, for there is no room below one on the ground. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void aSharksuckerRidesBelowAShark(GameTestHelper helper)
    {
        fill(helper);
        helper.getLevel().setDayTime(NOON);
        WildAnimal sucker = add(helper.getLevel(), species("live_sharksucker"), helper.absoluteVec(new Vec3(10.5, 3.0, 10.5)), 40.0);
        WildAnimal shark = add(helper.getLevel(), species("leopard_shark"), helper.absoluteVec(new Vec3(14.5, 3.0, 10.5)), 140.0);
        helper.onEachTick(() ->
        {
            sucker.setNoActionTime(0);
            shark.setNoActionTime(0);
        });
        helper.succeedWhen(() -> helper.assertTrue(sucker.getVehicle() == shark && shark.getHealth() == shark.getMaxHealth(), "The sharksucker holds on to: " + sucker.getVehicle()));
    }

    /** It starts out of the shark's way, finds it and stays near it for five seconds. The shark would eat any other fish of that size. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void aPilotFishEscortsAShark(GameTestHelper helper)
    {
        fill(helper);
        helper.getLevel().setDayTime(NOON);
        WildAnimal pilot = add(helper.getLevel(), species("pilot_fish"), helper.absoluteVec(new Vec3(5.5, 3.0, 5.5)), 30.0);
        WildAnimal shark = add(helper.getLevel(), species("oceanic_whitetip_shark"), helper.absoluteVec(new Vec3(14.5, 3.0, 10.5)), 150.0);
        helper.assertTrue(!shark.species().eats(150.0, pilot.species(), 30.0), "The shark eats its pilot fish");
        int[] together = {0};
        helper.onEachTick(() ->
        {
            pilot.setNoActionTime(0);
            shark.setNoActionTime(0);
            together[0] = pilot.isAlive() && pilot.distanceTo(shark) < 3.0F ? together[0] + 1 : 0;
        });
        helper.succeedWhen(() -> helper.assertTrue(together[0] >= 100, "Ticks together: " + together[0] + ", apart: " + pilot.distanceTo(shark)));
    }

    /** One finds a host by itself. A meal takes too long to wait for, so that of another is over at once, and its host lives. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void aLampreyFeedsOnALargerFish(GameTestHelper helper)
    {
        fill(helper);
        helper.getLevel().setDayTime(NOON);
        WildAnimal lamprey = add(helper.getLevel(), species("sea_lamprey"), helper.absoluteVec(new Vec3(10.5, 3.0, 10.5)), 60.0);
        WildAnimal host = add(helper.getLevel(), species("atlantic_cod"), helper.absoluteVec(new Vec3(14.5, 3.0, 10.5)), 90.0);
        WildAnimal sated = add(helper.getLevel(), species("sea_lamprey"), helper.absoluteVec(new Vec3(10.5, 3.0, 5.5)), 60.0);
        WildAnimal bled = add(helper.getLevel(), species("atlantic_cod"), helper.absoluteVec(new Vec3(14.5, 3.0, 5.5)), 90.0);
        sated.startRiding(bled);
        helper.onEachTick(() ->
        {
            lamprey.setNoActionTime(0);
            host.setNoActionTime(0);
        });
        helper.succeedWhen(() -> helper.assertTrue(lamprey.getVehicle() instanceof WildAnimal && sated.getVehicle() == null && bled.getHealth() < bled.getMaxHealth() && bled.isAlive(),
            "The lamprey holds on to: " + lamprey.getVehicle() + ", the sated one to: " + sated.getVehicle() + ", health of its host: " + bled.getHealth()));
    }

    /** It starts at the bottom, comes up, and stays in the upper two of four blocks of water. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 2400)
    public static void aGarfishKeepsNearTheSurface(GameTestHelper helper)
    {
        fill(helper);
        // A large one, for small ones take minutes to swim a few legs. It starts as far above the block's floor as it stops
        // short of a goal, where it once waited for ever.
        WildAnimal fish = add(helper.getLevel(), species("garfish"), helper.absoluteVec(new Vec3(10.5, 2.35, 10.5)), 90.0);
        double middle = helper.absoluteVec(new Vec3(0.0, 4.0, 0.0)).y;
        int[] ticksAbove = {0};
        helper.onEachTick(() ->
        {
            // Without a player near them animals stop swimming about.
            fish.setNoActionTime(0);
            ticksAbove[0] = fish.getY() > middle - 0.4 ? ticksAbove[0] + 1 : 0;
        });
        helper.succeedWhen(() -> helper.assertTrue(ticksAbove[0] > 600, "It has been near the surface for " + ticksAbove[0] + " ticks and is " + (fish.getY() - middle) + " blocks above the middle"));
    }

    /**
     * They hunt, each for itself, and yet have to stay together. The fish that is nearest to them is behind glass.
     * Half of their strikes miss, and after each miss they pause: with less time, bad luck alone fails the test now and then.
     */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, timeoutTicks = 6000)
    public static void barracudasHuntAndStayAShoal(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        List<WildFish> shoal = new ArrayList<>();
        for (int i = 0; i < 4; i++)
            shoal.add((WildFish) add(level, species("yellowmouth_barracuda"), helper.absoluteVec(new Vec3(8.5 + i, 3.5, 5.5)), 50.0));
        // As those that appear together do. Strangers might become two pairs.
        shoal.stream().skip(1).forEach(fish -> fish.follow(shoal.get(0)));
        for (int i = 0; i < 6; i++)
            add(level, species("mediterranean_damselfish"), helper.absoluteVec(new Vec3(5.5 + i, 3.5, 15.5)), 12.0);
        BlockPos cell = new BlockPos(9, 3, 8);
        for (Direction side : Direction.values())
            helper.setBlock(cell.relative(side), Blocks.GLASS);
        add(level, species("mediterranean_damselfish"), helper.absoluteVec(Vec3.atCenterOf(cell)), 12.0).setNoAi(true);
        // Without a player near them animals stop swimming about, and hunters and prey would not meet.
        helper.onEachTick(() -> level.getEntitiesOfClass(WildAnimal.class, bounds(helper)).forEach(fish -> fish.setNoActionTime(0)));
        helper.succeedWhen(() ->
        {
            helper.assertTrue(shoal.stream().mapToInt(WildAnimal::catches).sum() > 0, "They have caught nothing after " + shoal.stream().mapToInt(WildAnimal::strikes).sum() + " strikes");
            helper.assertTrue(shoal.stream().anyMatch(fish -> fish.shoalSize() == shoal.size()), "They are no longer one shoal");
        });
    }

    /** A perch is up by day, a tench by night, and the other one lies on the bottom meanwhile. Alone in its batch, because it moves the sun. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.time", timeoutTicks = 6000)
    public static void someFishRestAtNightAndOthersByDay(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        // Near the bottom, for in a tank they take minutes to sink.
        WildAnimal perch = add(level, species("european_perch"), helper.absoluteVec(new Vec3(6.5, 2.5, 10.5)), 22.0);
        WildAnimal tench = add(level, species("tench"), helper.absoluteVec(new Vec3(14.5, 2.5, 10.5)), 32.0);
        double bottom = helper.absoluteVec(new Vec3(0.0, 2.0, 0.0)).y;
        long before = level.getDayTime();
        boolean[] night = {false};
        List<Vec3> perchWas = new ArrayList<>();
        List<Vec3> tenchWas = new ArrayList<>();
        level.setDayTime(NOON);
        helper.onEachTick(() ->
        {
            // Without a player near them animals stop swimming about.
            List.of(perch, tench).forEach(fish -> fish.setNoActionTime(0));
            perchWas.add(perch.position());
            tenchWas.add(tench.position());
        });
        helper.succeedWhen(() ->
        {
            WildAnimal resting = night[0] ? perch : tench;
            double rested = distanceOverFiveSeconds(night[0] ? perchWas : tenchWas);
            double swum = distanceOverFiveSeconds(night[0] ? tenchWas : perchWas);
            String who = resting.species().id() + (night[0] ? " at night" : " by day");
            helper.assertTrue(resting.getY() - bottom < 0.1 && rested < 0.3, who + " is " + (resting.getY() - bottom) + " above the bottom and swam " + rested);
            // A tench is slow: it covers 0.8 blocks in this time.
            helper.assertTrue(swum > 0.5, "Beside a resting " + who + " the other one only swam " + swum);
            if (!night[0])
            {
                night[0] = true;
                level.setDayTime(MIDNIGHT);
                perchWas.clear();
                tenchWas.clear();
                helper.fail("The night is still to come");
            }
            level.setDayTime(before);
        });
    }

    private static double distanceOverFiveSeconds(List<Vec3> places)
    {
        return places.size() < 100 ? Double.NaN : places.get(places.size() - 100).distanceTo(places.get(places.size() - 1));
    }

    // ---- the field guide

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aWildFishInViewComesIntoTheGuide(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(10.5, 6.2, 10.5)));
        add(helper.getLevel(), species("european_perch"), helper.absoluteVec(new Vec3(10.5, 4.0, 15.5)), 25.0).setNoAi(true);
        add(helper.getLevel(), species("common_roach"), helper.absoluteVec(new Vec3(10.5, 4.0, 5.5)), 25.0).setNoAi(true);
        WildAnimal kept = add(helper.getLevel(), species("northern_pike"), helper.absoluteVec(new Vec3(11.5, 4.0, 15.5)), 30.0);
        kept.setNoAi(true);
        kept.setFromBucket(true);
        player.lookAt(EntityAnchorArgument.Anchor.EYES, helper.absoluteVec(new Vec3(10.5, 4.0, 15.5)));
        helper.runAfterDelay(15, () -> helper.assertTrue(FieldGuide.journalOf(player).entry("european_perch") == null, "A glance was enough"));
        helper.runAfterDelay(60, () ->
        {
            Journal journal = FieldGuide.journalOf(player);
            helper.assertTrue(journal.entry("european_perch") != null && !journal.entry("european_perch").isCaught(), "The perch was not noticed");
            helper.assertTrue(journal.entry("common_roach") == null, "The player has eyes in the back of the head");
            helper.assertTrue(journal.entry("northern_pike") == null, "A fish that somebody keeps was taken for a wild one");
            helper.assertTrue(TestPlayers.hasAdvancement(player, "first_sight"), "There was no advancement for it");
            player.discard();
            helper.succeed();
        });
    }

    /** The guide opens at what this finds. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void theGuideKnowsWhichAnimalIsPointedAt(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(10.5, 3.0, 10.5)));
        WildAnimal perch = add(helper.getLevel(), species("european_perch"), helper.absoluteVec(new Vec3(10.5, 4.0, 14.0)), 25.0);
        perch.setNoAi(true);
        WildAnimal whale = add(helper.getLevel(), species("sperm_whale"), helper.absoluteVec(new Vec3(10.5, 3.0, 6.0)), 1100.0);
        whale.setNoAi(true);
        // The parts of the whale take their places in its first tick.
        helper.runAfterDelay(2, () ->
        {
            Entity head = whale.getParts()[whale.getParts().length - 1];
            player.lookAt(EntityAnchorArgument.Anchor.EYES, perch.getBoundingBox().getCenter());
            WildAnimal first = Watching.lookedAt(player, animal -> true);
            player.lookAt(EntityAnchorArgument.Anchor.EYES, player.getEyePosition().add(0.0, 5.0, 0.0));
            WildAnimal none = Watching.lookedAt(player, animal -> true);
            Vec3 middle = head.getBoundingBox().getCenter();
            player.setPos(middle.x, middle.y - player.getEyeHeight(), middle.z + 0.5 * head.getBbWidth() + 2.0);
            player.lookAt(EntityAnchorArgument.Anchor.EYES, middle);
            WildAnimal last = Watching.lookedAt(player, animal -> true);
            player.discard();
            helper.assertTrue(first == perch, "Instead of the perch it finds " + first);
            helper.assertTrue(none == null, "Above the player it finds " + none);
            helper.assertTrue(last == whale, "At the head of the whale it finds " + last);
            helper.succeed();
        });
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void aSpyglassReachesFarther(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(2.5, 3.0, 2.5)));
        Vec3 place = helper.absoluteVec(new Vec3(WIDTH - 3.5, 4.0, WIDTH - 3.5));
        add(helper.getLevel(), species("european_perch"), place, 25.0).setNoAi(true);
        player.lookAt(EntityAnchorArgument.Anchor.EYES, place);
        for (int look = 0; look < 6; look++)
            Watching.look(player);
        helper.assertTrue(FieldGuide.journalOf(player).entry("european_perch") == null, "It was noticed from " + player.getEyePosition().distanceTo(place) + " blocks away");
        player.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.SPYGLASS));
        player.startUsingItem(InteractionHand.MAIN_HAND);
        for (int look = 0; look < 6; look++)
            Watching.look(player);
        boolean noticed = FieldGuide.journalOf(player).entry("european_perch") != null;
        player.discard();
        helper.assertTrue(noticed, "Not even the spyglass helped");
        helper.succeed();
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void onlyAWildFishInTheBucketIsACatch(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        WildSpecies perch = species("european_perch");
        ServerPlayer first = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 1.5)));
        ServerPlayer second = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 3.5)));
        first.getAbilities().instabuild = false;
        first.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.WATER_BUCKET));
        add(level, perch, helper.absoluteVec(Vec3.atCenterOf(MIDDLE)), LENGTH).interact(first, InteractionHand.MAIN_HAND);
        ItemStack bucket = first.getMainHandItem();
        ((MobBucketItem) bucket.getItem()).checkExtraContent(null, level, bucket, helper.absolutePos(MIDDLE));
        second.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.WATER_BUCKET));
        WildAnimal released = fish(helper).get(0);
        released.interact(second, InteractionHand.MAIN_HAND);
        Journal.Entry caught = FieldGuide.journalOf(first).entry(perch.id());
        Journal.Entry taken = FieldGuide.journalOf(second).entry(perch.id());
        first.discard();
        second.discard();
        helper.assertTrue(caught != null && caught.longest() == Math.round(LENGTH), "Of the wild one the guide knows " + caught);
        helper.assertTrue(released.isRemoved() && taken == null, "Of the released one the guide knows " + taken);
        helper.succeed();
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void knowledgeOutlivesThePlayer(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 1.5)));
        WildSpecies perch = species("european_perch");
        FieldGuide.landed(player, perch, 30.0);
        FieldGuide.landed(player, perch, 25.0);
        ServerPlayer again = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 1.5)));
        again.restoreFrom(player, false);
        Journal.Entry entry = FieldGuide.journalOf(again).entry(perch.id());
        helper.assertTrue(entry != null && entry.longest() == 30, "After death the player knows " + entry);
        helper.assertTrue(!TestPlayers.hasAdvancement(player, "a_big_one"), "30 cm is no big perch");
        FieldGuide.landed(player, perch, 40.0);
        helper.assertTrue(TestPlayers.hasAdvancement(player, "a_big_one"), "40 cm is a big perch");
        player.discard();
        again.discard();
        helper.succeed();
    }

    /** The command shows all species, and the player's own discoveries are the same afterwards. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void revealingTheGuideCanBeUndone(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 1.5)));
        FieldGuide.landed(player, species("european_perch"), 30.0);
        reveal(player, "on", 0);
        helper.assertTrue(speciesShownTo(player) == 1, "A player without permission revealed the guide");
        reveal(player, "on", 2);
        helper.assertTrue(speciesShownTo(player) == WildlifeEntities.species().size(), "Revealed, the guide shows only " + speciesShownTo(player) + " species");
        helper.assertTrue(FieldGuide.pagesFor(player).entry("european_perch").longest() == 30, "Revealing hides the longest catch");
        helper.assertTrue(FieldGuide.journalOf(player).entry("common_roach") == null, "Revealing wrote into the journal");
        FieldGuide.landed(player, species("northern_pike"), 60.0);
        ServerPlayer again = player(helper, helper.absoluteVec(new Vec3(1.5, 7.0, 1.5)));
        again.restoreFrom(player, false);
        helper.assertTrue(speciesShownTo(again) == WildlifeEntities.species().size(), "Death hides the guide again");
        reveal(again, "off", 2);
        helper.assertTrue(speciesShownTo(again) == 2, "Hidden again, the guide shows " + speciesShownTo(again) + " species instead of the 2 caught");
        helper.assertTrue(!TestPlayers.hasAdvancement(player, "complete_guide"), "Revealing completed the guide");
        player.discard();
        again.discard();
        helper.succeed();
    }

    private static void reveal(ServerPlayer player, String state, int permission)
    {
        player.server.getCommands().performPrefixedCommand(player.createCommandSourceStack().withPermission(permission), "waterwildlife guide reveal " + state);
    }

    private static long speciesShownTo(ServerPlayer player)
    {
        Journal pages = FieldGuide.pagesFor(player);
        return WildlifeEntities.species().stream().filter(species -> pages.entry(species.id()) != null).count();
    }

    /** Every name that the code awards has to be in the data, down to each species. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void theGuideCanBeCompleted(GameTestHelper helper)
    {
        fill(helper);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(10.5, 6.2, 10.5)));
        Vec3 place = helper.absoluteVec(new Vec3(10.5, 4.0, 14.5));
        for (WildSpecies species : WildlifeEntities.species())
        {
            helper.assertTrue(!TestPlayers.hasAdvancement(player, "complete_guide"), "The guide is complete without " + species.id());
            add(helper.getLevel(), species, place, 25.0).hurt(helper.getLevel().damageSources().playerAttack(player), Float.MAX_VALUE);
        }
        helper.assertTrue(TestPlayers.hasAdvancement(player, "complete_guide"), "Every species was seen, but the guide is not complete");
        WildAnimal pike = add(helper.getLevel(), species("northern_pike"), place, 60.0);
        player.lookAt(EntityAnchorArgument.Anchor.EYES, place.subtract(0.0, 0.0, 9.0));
        FieldGuide.struck(pike);
        helper.assertTrue(!TestPlayers.hasAdvancement(player, "the_strike"), "The player looked away");
        player.lookAt(EntityAnchorArgument.Anchor.EYES, place);
        FieldGuide.struck(pike);
        helper.assertTrue(TestPlayers.hasAdvancement(player, "the_strike"), "The player saw the strike");
        player.discard();
        helper.succeed();
    }

    // ---- whole waters

    /** The spawner may only take away what it brought, or what vanilla spawned in the same way. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.leaving")
    public static void onlyFishThatCameByThemselvesLeave(GameTestHelper helper)
    {
        fill(helper);
        ServerLevel level = helper.getLevel();
        WildSpecies perch = species("european_perch");
        BlockPos middle = helper.absolutePos(MIDDLE);
        ServerPlayer player = player(helper, Vec3.atCenterOf(middle.above(4)));
        int before = settledAround(level, player, perch);

        List<WildAnimal> placed = new ArrayList<>();
        placed.add(add(level, perch, Vec3.atCenterOf(middle), LENGTH));
        for (MobSpawnType reason : List.of(MobSpawnType.SPAWN_EGG, MobSpawnType.COMMAND, MobSpawnType.SPAWNER, MobSpawnType.DISPENSER))
            placed.add(perch.type().get().spawn(level, middle, reason));
        List<WildAnimal> settled = new ArrayList<>();
        for (MobSpawnType reason : List.of(MobSpawnType.NATURAL, MobSpawnType.CHUNK_GENERATION))
            settled.add(perch.type().get().spawn(level, middle, reason));
        WildAnimal loaded = create(level, perch, LENGTH);
        loaded.load(settled.get(0).saveWithoutId(new CompoundTag()));
        helper.assertTrue(loaded.isSettled(), "It has forgotten that it came by itself");
        WildAnimal named = perch.type().get().spawn(level, middle, MobSpawnType.NATURAL);
        named.setCustomName(Component.literal("Paul"));
        placed.add(named);

        int now = settledAround(level, player, perch);
        helper.assertTrue(now == before + settled.size(), now - before + " fish count towards the limit instead of " + settled.size());
        player.setPos(Vec3.atCenterOf(middle.above(150)));
        settledAround(level, player, perch);
        helper.assertTrue(placed.stream().allMatch(Entity::isAlive), "A fish that someone put there was taken away");
        helper.assertTrue(settled.stream().noneMatch(Entity::isAlive), "A fish that came by itself has stayed");
        player.discard();
        helper.succeed();
    }

    /** Also makes the spawner take away what is too far from everyone. */
    private static int settledAround(ServerLevel level, ServerPlayer player, WildSpecies species)
    {
        return WildlifeSpawner.of(level).report(level, player).counts().getOrDefault(species.id(), 0);
    }

    /** Other aquatic mobs stay away if the config says so, but not what someone puts there, and never ours. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN)
    public static void otherAquaticMobsCanBeTurnedOff(GameTestHelper helper)
    {
        TestSpawns.withConfig(() -> turnOffOtherAquaticMobs(helper));
        helper.succeed();
    }

    private static void turnOffOtherAquaticMobs(GameTestHelper helper)
    {
        for (VanillaAquatic mob : VanillaAquatic.values())
            assertSpawns(helper, mob.type(), true);
        try
        {
            for (VanillaAquatic mob : VanillaAquatic.values())
            {
                TestSpawns.disable(mob, true);
                for (VanillaAquatic other : VanillaAquatic.values())
                    assertSpawns(helper, other.type(), other != mob);
                TestSpawns.disable(mob, false);
            }
            TestSpawns.disable(VanillaAquatic.COD, true);
            helper.assertTrue(OtherAquatics.isCatchDisabled(new ItemStack(Items.COD), helper.getLevel()), "The rod still catches cod");
            helper.assertTrue(!OtherAquatics.isCatchDisabled(new ItemStack(Items.SALMON), helper.getLevel()), "The rod catches no salmon");
            TestSpawns.disable(VanillaAquatic.COD, false);

            TestSpawns.disableAllOthers(true);
            for (VanillaAquatic mob : VanillaAquatic.values())
                assertSpawns(helper, mob.type(), false);
            assertSpawns(helper, species("european_perch").type().get(), true);
            assertSpawns(helper, EntityType.COW, true);
            assertSpawns(helper, EntityType.ZOMBIE, true);
            helper.assertTrue(!OtherAquatics.isSpawnDisabled(EntityType.COD, helper.getLevel().getServer().getLevel(Level.NETHER)), "It reaches beyond the Overworld");
        }
        finally
        {
            TestSpawns.disableAllOthers(false);
            for (VanillaAquatic mob : VanillaAquatic.values())
                TestSpawns.disable(mob, false);
        }
    }

    private static void assertSpawns(GameTestHelper helper, EntityType<? extends Mob> type, boolean expected)
    {
        ServerLevel level = helper.getLevel();
        BlockPos pos = helper.absolutePos(MIDDLE);
        Mob mob = type.create(level);
        mob.moveTo(Vec3.atCenterOf(pos));
        helper.assertTrue(TestSpawns.isDrawn(type, level, pos) == expected, type + (expected ? " is not drawn" : " is still drawn"));
        for (MobSpawnType reason : List.of(MobSpawnType.NATURAL, MobSpawnType.CHUNK_GENERATION))
            helper.assertTrue(TestSpawns.isRefused(mob, level, reason) != expected, type + (expected ? " is refused for " : " may still appear for ") + reason);
        for (MobSpawnType reason : List.of(MobSpawnType.SPAWNER, MobSpawnType.SPAWN_EGG))
            helper.assertTrue(!TestSpawns.isRefused(mob, level, reason), type + " is refused for " + reason);
    }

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
            // Guests at an event need not belong to the water.
            List<WildAnimal> settled = level.getEntitiesOfClass(WildAnimal.class, new AABB(lake).inflate(60.0), fish -> fish.attendance() == null);
            helper.assertTrue(settled.size() >= 3, settled.size() + " fish live in the lake: " + WildlifeSpawner.of(level).report(level, player));
            // Not only in the lake: a sea may lie right beside it, with animals of its own.
            var belongs = WildlifeSpawner.of(level).report(level, player).belongs();
            for (WildAnimal fish : settled)
            {
                helper.assertTrue(belongs.containsKey(fish.species().id()), fish.species().id() + " does not belong here, but " + belongs.keySet());
                // The fish itself does not know as long as it has not lived for a tick.
                helper.assertTrue(level.getFluidState(fish.blockPosition()).is(FluidTags.WATER), fish.species().id() + " is not in the water");
            }
            level.getGameRules().getRule(GameRules.RULE_DOMOBSPAWNING).set(false, level.getServer());
            player.discard();
        });
    }

    /** A hall in the dark below solid rock has the fish of caves, and none of those that live above. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.caves", timeoutTicks = 1200)
    public static void aCaveFillsWithFishOfCaves(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        // Beyond all lakes of the cost test: one of those would still be remembered as it was under the sky.
        BlockPos lake = lake(level, FIRST_LAKE + 4 * (PLAYERS + 2));
        bury(level, lake);
        // The first look at a water is remembered for minutes, so the light has to be gone by then.
        helper.runAfterDelay(100, () ->
        {
            helper.assertTrue(level.getBrightness(LightLayer.SKY, lake) == 0, "It is not dark");
            ServerPlayer player = player(helper, Vec3.atCenterOf(lake.above(3)));
            // Not every realm has cave fish for every climate, and not every cave has those of its realm.
            for (Realm realm : Realm.values())
            {
                if (WildlifeSpawner.of(level).report(level, player).belongs().isEmpty())
                    region(player, "set " + realm.name().toLowerCase(Locale.ROOT), 2);
            }
            helper.assertTrue(LocalWaters.around(player).keySet().equals(Set.of(Waters.CAVE)), "Around are " + LocalWaters.around(player));
            level.getGameRules().getRule(GameRules.RULE_DOMOBSPAWNING).set(true, level.getServer());
            helper.succeedWhen(() ->
            {
                List<WildAnimal> settled = level.getEntitiesOfClass(WildAnimal.class, new AABB(lake).inflate(40.0));
                helper.assertTrue(settled.size() >= 3, settled.size() + " fish live in the cave: " + WildlifeSpawner.of(level).report(level, player));
                for (WildAnimal fish : settled)
                    helper.assertTrue(fish.species().habitat().isOnlyInCaves(), fish.species().id() + " does not live in caves");
                level.getGameRules().getRule(GameRules.RULE_DOMOBSPAWNING).set(false, level.getServer());
                region(player, "reset", 2);
                player.discard();
            });
        });
    }

    /** Closes the room above a lake with rock, high enough for a player and deep enough to count as a cave. */
    private static void bury(ServerLevel level, BlockPos lake)
    {
        int half = WaterSurvey.REGION_SIZE / 2;
        int roof = 12;
        for (int dx = -half; dx < half; dx++)
        {
            for (int dz = -half; dz < half; dz++)
            {
                boolean wall = dx == -half || dz == -half || dx == half - 1 || dz == half - 1;
                for (int dy = wall ? -LAKE_DEPTH : roof; dy <= roof; dy++)
                    level.setBlock(lake.offset(dx, dy, dz), Blocks.STONE.defaultBlockState(), Block.UPDATE_CLIENTS);
            }
        }
    }

    /** The End is temperate and would suit perch, but nobody has asked for animals there. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.dimensions")
    public static void otherDimensionsStayEmptyUnlessListed(GameTestHelper helper)
    {
        ServerLevel end = helper.getLevel().getServer().getLevel(Level.END);
        helper.assertTrue(end != null && WildlifeConfig.additionalDimensions().isEmpty(), "Needs an End and the default config");
        WildlifeSpawner spawner = WildlifeSpawner.of(end);
        BlockPos lake = lake(end, FIRST_LAKE);
        // Dug at the height of one corner, it may lie buried under an island that begins beside it.
        for (int region = FIRST_LAKE - 4; spawner.kindAt(end, lake) == null && region > -FIRST_LAKE; region -= 4)
            lake = lake(end, region);
        helper.assertTrue(spawner.kindAt(end, lake) != null, "No lake was found");
        helper.assertTrue(spawner.communityAt(end, lake).isEmpty(), "In the End live " + spawner.communityAt(end, lake).keySet());
        helper.succeed();
    }

    /** An administrator can give a water another part of the world, and take that back. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.regions")
    public static void aCommandChoosesTheRegion(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        ServerPlayer player = player(helper, Vec3.atCenterOf(lakeWithFish(level).above(3)));
        int x = Math.floorDiv(player.getBlockX(), Community.CELL_SIZE);
        int z = Math.floorDiv(player.getBlockZ(), Community.CELL_SIZE);
        ChosenRealms chosen = ChosenRealms.of(level);
        region(player, "set east_asia", 0);
        helper.assertTrue(chosen.at(x, z, Waters.INLAND) == null, "A player without permission chose a region");
        region(player, "set east_asia", 2);
        region(player, "set europe swamp", 2);
        region(player, "set western_pacific ~ ~ ~600 ~", 2);
        helper.assertTrue(chosen.at(x, z, Waters.INLAND) == Realm.EAST_ASIA && chosen.at(x, z, Waters.SWAMP) == Realm.EUROPE && chosen.at(x, z, Waters.SEA) == Realm.WESTERN_PACIFIC, "Not chosen");
        helper.assertTrue(chosen.at(x + 2, z, Waters.SEA) == Realm.WESTERN_PACIFIC && chosen.at(x, z + 1, Waters.SEA) == null, "The rectangle is wrong");
        helper.assertTrue(chosen.at(x + 40, z, Waters.INLAND) == null, "It reaches too far");

        CompoundTag saved = new CompoundTag();
        chosen.write(saved);
        ChosenRealms loaded = ChosenRealms.load(saved);
        helper.assertTrue(loaded.at(x, z, Waters.INLAND) == Realm.EAST_ASIA && loaded.at(x + 2, z, Waters.SEA) == Realm.WESTERN_PACIFIC, "Loaded was " + saved);

        region(player, "reset inland", 2);
        helper.assertTrue(chosen.at(x, z, Waters.INLAND) == null && chosen.at(x, z, Waters.SWAMP) == Realm.EUROPE, "The wrong waters were reset");
        region(player, "reset ~ ~ ~600 ~", 2);
        region(player, "reset", 2);
        helper.assertTrue(chosen.at(x, z, Waters.SWAMP) == null && chosen.at(x + 2, z, Waters.SEA) == null, "Not reset");
        player.discard();
        helper.succeed();
    }

    /** Whoever holds the guide learns the region of the nearest water once, and again when it is another. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.regions_told")
    public static void theGuideInHandTellsTheRegion(GameTestHelper helper)
    {
        ServerPlayer player = player(helper, Vec3.atCenterOf(lakeWithFish(helper.getLevel()).above(3)));
        try
        {
            // The seed may have put the lake into an ocean, or into a climate for which some realms have no species.
            Waters waters = LocalWaters.around(player).keySet().iterator().next();
            List<Realm> settled = new ArrayList<>();
            for (Realm realm : Realm.values())
            {
                region(player, "set " + realm.name().toLowerCase(Locale.ROOT), 2);
                if (LocalWaters.around(player).get(waters) == realm)
                    settled.add(realm);
            }
            helper.assertTrue(settled.size() > 1, "Only " + settled + " can be chosen");
            Realm first = settled.get(0);
            Realm second = settled.get(1);
            region(player, "set " + first.name().toLowerCase(Locale.ROOT), 2);
            helper.assertTrue(LocalWaters.around(player).get(waters) == first, "Around are " + LocalWaters.around(player));
            helper.assertTrue(LocalWaters.news(player) == null, "Told without the guide");
            player.setItemInHand(InteractionHand.OFF_HAND, new ItemStack(WildlifeItems.FIELD_GUIDE.get()));
            helper.assertTrue(LocalWaters.text(waters, first).equals(LocalWaters.news(player)), "Not told on taking the guide in hand");
            helper.assertTrue(LocalWaters.news(player) == null, "Told twice");
            region(player, "set " + second.name().toLowerCase(Locale.ROOT), 2);
            helper.assertTrue(LocalWaters.text(waters, second).equals(LocalWaters.news(player)), "Not told about another region");
            player.setItemInHand(InteractionHand.OFF_HAND, ItemStack.EMPTY);
            LocalWaters.news(player);
            player.setItemInHand(InteractionHand.OFF_HAND, new ItemStack(WildlifeItems.FIELD_GUIDE.get()));
            helper.assertTrue(LocalWaters.news(player) != null, "Not told on taking the guide in hand again");
        }
        finally
        {
            // The other tests use the same lake.
            region(player, "reset", 2);
            player.discard();
        }
        helper.succeed();
    }

    private static void region(ServerPlayer player, String command, int permission)
    {
        player.server.getCommands().performPrefixedCommand(player.createCommandSourceStack().withPermission(permission), "waterwildlife region " + command);
    }

    /** Only what a player takes from the fish that live here counts, it outlasts a restart, and some days heal it. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.populations")
    public static void anOverfishedLakeRecovers(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        WildlifeSpawner spawner = WildlifeSpawner.of(level);
        BlockPos lake = lakeWithFish(level);
        BlockPos water = lake.below(2);
        ServerPlayer player = player(helper, Vec3.atCenterOf(lake.above(3)));
        player.getAbilities().instabuild = false;
        long time = level.getDayTime();
        // The tests of fishing may have caught something here already.
        level.setDayTime(time + 60L * Level.TICKS_PER_DAY);
        spawner.levelAt(level, water, species("european_perch"));
        level.setDayTime(time);
        // The one there is most of, so that a quarter of it is still some.
        WildSpecies species = spawner.report(level, player).limits().entrySet().stream().max(Map.Entry.comparingByValue()).map(entry -> species(entry.getKey())).orElseThrow();
        int usual = spawner.report(level, player).limits().get(species.id());

        kill(level, add(level, species, Vec3.atCenterOf(water), 15.0), player);
        kill(level, settled(level, species, water), null);
        settled(level, species, water).discard();
        helper.assertTrue(spawner.levelAt(level, water, species) == 1.0, "A placed fish, an accident or an eaten one was counted");

        kill(level, settled(level, species, water), player);
        double afterKill = spawner.levelAt(level, water, species);
        player.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.WATER_BUCKET));
        settled(level, species, water).interact(player, InteractionHand.MAIN_HAND);
        double afterBucket = spawner.levelAt(level, water, species);
        helper.assertTrue(afterKill < 1.0 && Math.abs(1.0 - afterBucket - 2.0 * (1.0 - afterKill)) < 1.0e-6, "One less gave " + afterKill + ", two less " + afterBucket);

        for (int i = 0; i < 1000; i++)
            spawner.taken(level, water, species);
        double lowest = spawner.levelAt(level, water, species);
        WildlifeSpawner.Report fished = spawner.report(level, player);
        int left = fished.limits().get(species.id());
        // Where the seed put natural water beside the lake, that is still full and counts as well.
        double around = fished.levels().get(species.id());
        helper.assertTrue(lowest == WildlifeConfig.lowestLevel() && around >= lowest && around < 1.0 && left == Math.round(around * usual),
            left + " of " + usual + " are left at " + lowest + ", and " + around + " with the waters around");

        CompoundTag saved = new CompoundTag();
        Populations.of(level).write(saved);
        CompoundTag again = new CompoundTag();
        Populations.load(level, saved).write(again);
        helper.assertTrue(saved.equals(again) && saved.toString().contains(species.id()), "Saved was " + saved + ", loaded " + again);

        level.setDayTime(time + Level.TICKS_PER_DAY);
        double nextDay = spawner.levelAt(level, water, species);
        level.setDayTime(time + 7L * Level.TICKS_PER_DAY);
        double nextWeek = spawner.levelAt(level, water, species);
        // Until nothing is remembered, so that the other tests find a full lake.
        level.setDayTime(time + 60L * Level.TICKS_PER_DAY);
        double later = spawner.levelAt(level, water, species);
        level.setDayTime(time);
        player.discard();
        // How far a day brings it depends on the species: one as light as a neon tetra is almost back by then.
        helper.assertTrue(nextDay > lowest && nextDay < 1.0 && nextWeek > 0.9 && later == 1.0, "After a day " + nextDay + ", after a week " + nextWeek + ", later " + later);
        helper.succeed();
    }

    private static WildAnimal settled(ServerLevel level, WildSpecies species, BlockPos place)
    {
        WildAnimal fish = add(level, species, Vec3.atCenterOf(place), 15.0);
        fish.setSettled();
        return fish;
    }

    private static void kill(ServerLevel level, WildAnimal fish, @Nullable ServerPlayer killer)
    {
        fish.hurt(killer == null ? level.damageSources().genericKill() : level.damageSources().playerAttack(killer), Float.MAX_VALUE);
    }

    /** Two shoals side by side, with someone at the glass. One of them is hurt. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.tanks", timeoutTicks = 3400)
    public static void fishAreCalmInATank(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        long time = level.getDayTime();
        level.setDayTime(6000L);
        glass(helper);
        carve(helper, new BlockPos(2, 2, 2), new BlockPos(8, 5, 5));
        carve(helper, new BlockPos(2, 2, 7), new BlockPos(8, 5, 10));
        List<WildAnimal> shoal = new ArrayList<>();
        List<WildAnimal> neighbours = new ArrayList<>();
        for (int i = 0; i < 10; i++)
        {
            shoal.add(add(level, species("common_roach"), helper.absoluteVec(new Vec3(3.0 + 0.5 * i, 3.5, 4.0)), 20.0));
            neighbours.add(add(level, species("common_roach"), helper.absoluteVec(new Vec3(3.0 + 0.5 * i, 3.5, 9.0)), 20.0));
        }
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(5.0, 2.5, 1.4)));
        // Over which blocks of the floor they came. How high they swim is up to the species: roach keep to the lower half.
        Set<BlockPos> visited = new HashSet<>();
        List<Double> speeds = new ArrayList<>();
        // At their pace the whole shoal needs a while to get round.
        int watched = 3150;
        helper.onEachTick(() ->
        {
            if (helper.getTick() < 150 || helper.getTick() > watched)
                return;
            for (WildAnimal fish : shoal)
            {
                helper.assertTrue(fish.isInWater(), "A fish left the tank");
                helper.assertTrue(fish.threat() == null, "A fish took fright at someone outside");
                visited.add(fish.blockPosition().atY(0));
                speeds.add(fish.position().distanceTo(new Vec3(fish.xOld, fish.yOld, fish.zOld)) * 20.0 / fish.lengthInBlocks());
            }
        });
        helper.runAfterDelay(watched + 10, () ->
        {
            player.discard();
            level.setDayTime(time);
            double speed = median(speeds);
            LOGGER.info("Roach in a tank came over {} of 28 blocks of its floor at {} lengths per second", visited.size(), String.format("%.2f", speed));
            helper.assertTrue(visited.size() > 18, "They came over only " + visited.size() + " of 28 blocks of the floor");
            helper.assertTrue(speed < 1.4, "They rush about at " + speed + " lengths per second");
            shoal.get(0).hurt(level.damageSources().generic(), 0.1F);
            helper.assertTrue(shoal.stream().filter(fish -> fish.threat() != null).count() > 1, "The shoal did not notice");
            helper.assertTrue(neighbours.stream().allMatch(fish -> fish.threat() == null), "The next tank took fright too");
            helper.succeed();
        });
    }

    /** From two fish in a new tank to grown-up young. The days are skipped, as when nobody is near. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.breeding", timeoutTicks = 6000)
    public static void aPairRaisesYoungInATank(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        long time = level.getDayTime();
        level.setDayTime(6000L);
        glass(helper);
        carve(helper, new BlockPos(5, 2, 5), new BlockPos(11, 5, 10));
        WildSpecies species = species("freshwater_angelfish");
        double length = species.biology().typicalLength();
        WildAnimal first = add(level, species, helper.absoluteVec(new Vec3(7.0, 3.5, 7.0)), length);
        WildAnimal second = add(level, species, helper.absoluteVec(new Vec3(9.0, 3.5, 7.0)), length);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(8.0, 3.0, 2.0)));
        Tank bare = first.keeping().look(level);
        helper.assertTrue(bare != null && !bare.isOpen() && bare.volume() == 168.0 && bare.longest() == 7.0, "The tank was measured wrongly");
        helper.assertTrue(first.keeping().missing(level).containsAll(Set.of(BreedingNeed.PLACE, BreedingNeed.FOOD)) && !first.keeping().missing(level).contains(BreedingNeed.COMPANY),
            "A bare tank lacks " + first.keeping().missing(level));
        helper.setBlock(new BlockPos(6, 1, 6), Blocks.DIRT);
        helper.setBlock(new BlockPos(6, 2, 6), Blocks.SEAGRASS);
        helper.setBlock(new BlockPos(6, 1, 8), Blocks.STONE);
        // Whatever the climate of the test world is.
        double wanted = (species.habitat().minTemperature() + species.habitat().maxTemperature()) / 2.0;
        int blocks = (int) Math.round((wanted - bare.temperature(false)) / 0.25);
        for (int i = 0; i < Math.abs(blocks); i++)
            helper.setBlock(new BlockPos(5 + i % 7, 2 + i / 7, 4), blocks > 0 ? Blocks.MAGMA_BLOCK : Blocks.PACKED_ICE);
        Tanks.of(level).forget();
        for (int i = 0; i < 2; i++)
        {
            ItemEntity food = new ItemEntity(level, first.getX() + i, first.getY(), first.getZ(), new ItemStack(Items.COD, 8));
            food.setDeltaMovement(Vec3.ZERO);
            level.addFreshEntity(food);
        }
        int[] day = {0};
        helper.onEachTick(() ->
        {
            if (helper.getTick() % 120 != 0 || day[0] > 10 || first.keeping().partner() != null)
                return;
            List<WildAnimal> young = fish(helper).stream().filter(fish -> fish != first && fish != second).toList();
            if (young.isEmpty() && first.keeping().daysUntilYoung() == 0.0 && second.keeping().daysUntilYoung() == 0.0)
                return;
            if (day[0] == 1)
                young.forEach(fish -> helper.assertTrue(!fish.isWild() && !fish.keeping().isGrownUp() && fish.length() < 0.35 * length, "The young are " + fish.length() + " cm long"));
            level.setDayTime(level.getDayTime() + Level.TICKS_PER_DAY);
            day[0]++;
        });
        helper.succeedWhen(() ->
        {
            helper.assertTrue(day[0] > 10 && helper.getTick() % 120 == 110, "Nothing after " + day[0] + " days. Missing are " + first.keeping().missing(level));
            List<WildAnimal> all = fish(helper);
            helper.assertTrue(all.size() > 3 && all.stream().allMatch(fish -> fish.keeping().isGrownUp() || fish.length() < length), "There are " + all.size() + " fish");
            helper.assertTrue(all.stream().filter(fish -> fish.keeping().isGrownUp()).count() > 3, "The young did not grow up");
            helper.assertTrue(TestPlayers.hasAdvancement(player, "the_nursery"), "The keeper got no advancement");
            level.setDayTime(time);
            player.discard();
            helper.succeed();
        });
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.growth", timeoutTicks = 600)
    public static void aFishGrowsOnlyAsFarAsItsTankAllows(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        long time = level.getDayTime();
        glass(helper);
        carve(helper, new BlockPos(2, 2, 2), new BlockPos(2, 2, 2));
        carve(helper, new BlockPos(5, 2, 5), new BlockPos(15, 5, 15));
        WildSpecies species = species("northern_pike");
        WildAnimal cramped = add(level, species, helper.absoluteVec(new Vec3(2.5, 2.3, 2.5)), 12.0);
        WildAnimal free = add(level, species, helper.absoluteVec(new Vec3(10.0, 3.5, 10.0)), 12.0);
        helper.runAfterDelay(110, () -> level.setDayTime(time + 40L * Level.TICKS_PER_DAY));
        helper.runAfterDelay(320, () ->
        {
            level.setDayTime(time);
            helper.assertTrue(Math.abs(cramped.length() - 20.0) < 0.1, "In one block of water it grew to " + cramped.length() + " cm");
            ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(2.5, 1.0, 1.1)));
            player.lookAt(EntityAnchorArgument.Anchor.EYES, cramped.getBoundingBox().getCenter());
            WildAnimal seen = TankReport.lookedAt(player);
            player.discard();
            List<String> report = TankReport.of(cramped).stream().map(line -> line.getContents().toString()).toList();
            helper.assertTrue(seen == cramped && report.size() == 6, "The guide sees " + seen + " and says " + report);
            helper.assertTrue(cramped.isAlive() && cramped.getHealth() == cramped.getMaxHealth(), "It suffers");
            helper.assertTrue(cramped.keeping().missing(level).contains(BreedingNeed.ROOM), "There is no room for young");
            helper.assertTrue(free.length() > 0.9 * species.biology().typicalLength() && free.length() <= free.keeping().finalLength() + 1.0E-3, "With room it grew to " + free.length() + " cm");
            ItemStack bucket = new ItemStack(WildlifeItems.bucket(species));
            cramped.saveToBucketTag(bucket);
            WildAnimal again = create(level, species, 30.0);
            again.loadFromBucketTag(StackData.bucketData(bucket));
            helper.assertTrue(Math.abs(again.length() - cramped.length()) < 0.1 && again.keeping().finalLength() == cramped.keeping().finalLength(), "The bucket changed the fish");
            helper.succeed();
        });
    }

    /** With the hands of a player, because the two versions tell differently what lives in water. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.aquarium")
    public static void anAquariumIsOneTank(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        glass(helper);
        BlockPos first = new BlockPos(5, 3, 5);
        BlockPos last = new BlockPos(7, 3, 5);
        aquarium(helper, first, last);
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(6.5, 3.0, 3.5)));
        player.setGameMode(GameType.SURVIVAL);
        use(helper, player, new ItemStack(Items.WATER_BUCKET), first);
        BlockPos.betweenClosed(first, last).forEach(pos -> helper.assertBlockProperty(pos, AquariumBlock.FILLED, true));
        use(helper, player, new ItemStack(WildlifeItems.bucket(species("neon_tetra"))), last);
        List<WildAnimal> fish = fish(helper);
        helper.assertTrue(fish.size() == 1 && helper.absolutePos(last).equals(fish.get(0).blockPosition()), "The bucket released " + fish);
        use(helper, player, new ItemStack(Items.BUCKET), first);
        helper.assertTrue(player.getMainHandItem().is(Items.BUCKET), "The water was taken from under a fish");
        helper.setBlock(last, Blocks.AIR);
        Tank rest = Tanks.of(level).at(level, helper.absolutePos(first));
        player.discard();
        helper.assertTrue(rest != null && rest.volume() == 2.0 && rest.contains(fish.get(0).blockPosition()), "The fish did not move over");
        helper.assertBlockProperty(new BlockPos(6, 3, 5), AquariumBlock.JOINED.get(Direction.EAST), false);
        helper.succeed();
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.aquarium_ways")
    public static void aLargeFishKeepsOutOfATunnel(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        glass(helper);
        aquarium(helper, new BlockPos(3, 2, 3), new BlockPos(6, 4, 6));
        aquarium(helper, new BlockPos(7, 2, 4), new BlockPos(14, 2, 4));
        BlockPos start = helper.absolutePos(new BlockPos(4, 3, 4));
        for (BlockPos pos : BlockPos.betweenClosed(new BlockPos(3, 2, 3), new BlockPos(14, 4, 6)))
            if (helper.getBlockState(pos).getBlock() instanceof AquariumBlock)
                level.setBlockAndUpdate(helper.absolutePos(pos), helper.getBlockState(pos).setValue(AquariumBlock.FILLED, true));
        Tanks.of(level).forget();
        Tank tank = Tanks.of(level).at(level, start);
        // One of 60 cm could still turn round in the tunnel.
        WildAnimal pike = create(level, species("northern_pike"), 90.0);
        WildAnimal tetra = create(level, species("neon_tetra"), 3.0);
        double tunnel = helper.absoluteVec(new Vec3(7.0, 0.0, 0.0)).x;
        int visits = 0;
        for (int i = 0; i < 300; i++)
        {
            helper.assertTrue(tank.somewhere(pike).x < tunnel, "A pike wants into the tunnel");
            visits += tank.somewhere(tetra).x > tunnel ? 1 : 0;
        }
        helper.assertTrue(visits > 5, "The tetra knows no tunnel");
        helper.succeed();
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.aquarium_food", timeoutTicks = 400)
    public static void aHungryFishTakesFoodFromTheStore(GameTestHelper helper)
    {
        glass(helper);
        BlockPos first = new BlockPos(5, 3, 5);
        aquarium(helper, first, new BlockPos(7, 3, 6));
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(6.5, 3.0, 3.5)));
        player.setGameMode(GameType.SURVIVAL);
        use(helper, player, new ItemStack(Items.WATER_BUCKET), first);
        use(helper, player, new ItemStack(Items.WHEAT_SEEDS, 8), new BlockPos(7, 3, 5));
        use(helper, player, new ItemStack(WildlifeItems.bucket(species("neon_tetra"))), first);
        player.discard();
        WildAnimal fish = fish(helper).get(0);
        helper.succeedWhen(() ->
        {
            helper.assertTrue(food(helper, first, new BlockPos(7, 3, 6)) < 8, "Nothing fell into the water");
            helper.assertTrue(!fish.keeping().wantsFood(), "It has not eaten");
        });
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.aquarium_small")
    public static void aSmallAquariumKeepsItsFishWhenPickedUp(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        glass(helper);
        BlockPos place = new BlockPos(5, 3, 5);
        helper.setBlock(place, WildlifeBlocks.SMALL_DARK_AQUARIUM.get());
        ServerPlayer player = player(helper, helper.absoluteVec(new Vec3(5.5, 3.0, 3.5)));
        player.setGameMode(GameType.SURVIVAL);
        ItemStack tooLong = new ItemStack(WildlifeItems.bucket(species("european_perch")));
        create(level, species("european_perch"), 20.0).saveToBucketTag(tooLong);
        use(helper, player, tooLong, place);
        helper.assertTrue(cube(helper, place).fish().isEmpty(), "A perch of 20 cm was let in");
        use(helper, player, new ItemStack(WildlifeItems.bucket(species("neon_tetra"))), place);
        BlockPos pos = helper.absolutePos(place);
        List<ItemStack> drops = Block.getDrops(level.getBlockState(pos), level, pos, level.getBlockEntity(pos));
        helper.assertTrue(drops.size() == 1, "It drops " + drops);
        helper.setBlock(place, Blocks.AIR);
        use(helper, player, drops.get(0), place.below());
        player.discard();
        CubeEntity again = cube(helper, place);
        helper.assertTrue(again.isFilled() && CubeEntity.species(again.fish()) == species("neon_tetra"), "The fish is gone, there is " + again.fish());
        helper.succeed();
    }

    /**
     * Four players in four full waters. The figures are in the log, whether the test passes or not. Vanilla's
     * cod beside them tell how much of it any fish would cost, and how fast this computer is.
     */
    /** Far from every player, so that the spawner lets them be. */
    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.bait_ball", timeoutTicks = 600)
    public static void aBaitBallHoldsTogether(GameTestHelper helper)
    {
        fill(helper);
        BlockPos middle = helper.absolutePos(MIDDLE);
        Attendance attendance = new Attendance(WaterEvent.BAIT_BALL, 1L, 0, 0, middle, false);
        List<WildAnimal> ball = new ArrayList<>();
        for (int i = 0; i < 12; i++)
        {
            Vec3 place = Vec3.atCenterOf(helper.absolutePos(new BlockPos(2 + i % 4 * 5, 3, 2 + i / 4 * 7)));
            WildAnimal herring = settled(helper.getLevel(), species("atlantic_herring"), BlockPos.containing(place));
            herring.attend(attendance);
            ball.add(herring);
        }
        helper.succeedWhen(() ->
        {
            double spread = ball.stream().mapToDouble(fish -> fish.position().distanceTo(Vec3.atCenterOf(middle))).average().orElseThrow();
            helper.assertTrue(spread < 3.5, "The herring are " + spread + " blocks from the middle of their ball");
        });
    }

    @GameTest(templateNamespace = WaterWildlife.MOD_ID, template = BASIN, batch = "waterwildlife.event_guest", timeoutTicks = 300)
    public static void aGuestIsNoLossToTheWaterAndLeavesInTheEnd(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        WildlifeSpawner spawner = WildlifeSpawner.of(level);
        BlockPos water = lakeWithFish(level).below(2);
        // Nobody sees what happens at the lake from there, and yet the spawner looks after it.
        ServerPlayer player = player(helper, Vec3.atCenterOf(water.offset(50, 5, 0)));
        WildSpecies perch = species("european_perch");
        double before = spawner.levelAt(level, water, perch);
        // An event with a number that never comes up.
        Attendance attendance = new Attendance(WaterEvent.GATHERING, -7L, 0, 0, water, false);
        WildAnimal loaded = create(level, perch, 15.0);
        WildAnimal guest = settled(level, perch, water);
        guest.attend(attendance);
        loaded.load(guest.saveWithoutId(new CompoundTag()));
        helper.assertTrue(attendance.equals(loaded.attendance()), "Loaded as " + loaded.attendance());
        kill(level, guest, player);
        helper.assertTrue(spawner.levelAt(level, water, perch) == before, "The water has lost a fish that was only a guest");

        WildAnimal last = settled(level, perch, water);
        last.attend(attendance);
        helper.succeedWhen(() ->
        {
            helper.assertTrue(last.isRemoved(), "The guest is still there: " + last.attendance());
            player.discard();
        });
    }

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
                // Spread over the whole list, which has more species than there are animals here: whales and other late ones count too.
                WildSpecies species = all.get((i * (COUNTED_ANIMALS / PLAYERS) + j) * all.size() / COUNTED_ANIMALS);
                animals.add(add(level, species, somewhereIn(lake, level), species.biology().typicalLength()));
                Entity fish = EntityType.COD.create(level);
                fish.setPos(somewhereIn(lake, level));
                level.addFreshEntity(fish);
                cod.add(fish);
            }
        }
        List<Double> ours = new ArrayList<>();
        List<Double> vanilla = new ArrayList<>();
        List<Double> watching = new ArrayList<>();
        players.forEach(player -> player.setXRot(60.0F));
        // The first ticks show how fast Java compiles, not how fast the fish are.
        helper.onEachTick(() ->
        {
            double fish = millisToTick(level, animals);
            double others = millisToTick(level, cod);
            if (helper.getTick() < 400)
                return;
            ours.add(fish);
            vanilla.add(others);
            watching.add(millisToWatch(players));
        });
        helper.runAfterDelay(700, () ->
        {
            double spawner = WildlifeSpawner.of(level).averageMicros() / 1000.0 / WildlifeSpawner.INTERVAL;
            double perTick = median(ours) + spawner + median(watching);
            long alive = animals.stream().filter(Entity::isAlive).count();
            long codAlive = cod.stream().filter(Entity::isAlive).count();
            double inCod = perTick / alive / (median(vanilla) / codAlive);
            LOGGER.info("{} animals around {} players cost {} ms per tick, {} ms of it for the spawner and {} ms for the field guide; {} cod cost {} ms", alive, PLAYERS,
                String.format("%.3f", perTick), String.format("%.3f", spawner), String.format("%.4f", median(watching)), codAlive, String.format("%.3f", median(vanilla)));
            animals.forEach(Entity::discard);
            cod.forEach(Entity::discard);
            players.forEach(ServerPlayer::discard);
            helper.assertTrue(alive > COUNTED_ANIMALS / 2, "Only " + alive + " animals were left to measure");
            helper.assertTrue(inCod < COST_LIMIT, "One of our animals costs as much as " + inCod + " cod");
            helper.succeed();
        });
    }

    /** Per tick, although each player looks around only every so many. */
    private static double millisToWatch(List<ServerPlayer> players)
    {
        long start = System.nanoTime();
        players.forEach(Watching::look);
        return (System.nanoTime() - start) / 1.0e6 / Watching.INTERVAL;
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

    private static WildAnimal create(ServerLevel level, WildSpecies species, double length)
    {
        WildAnimal fish = species.type().get().create(level);
        fish.setLength(length);
        return fish;
    }

    /** Not through the helper, which makes its animals stay for good: then they are no wild ones. */
    private static WildAnimal add(ServerLevel level, WildSpecies species, Vec3 place, double length)
    {
        WildAnimal fish = create(level, species, length);
        fish.setPos(place);
        level.addFreshEntity(fish);
        return fish;
    }

    /** Block by block, as a player places them. */
    private static void aquarium(GameTestHelper helper, BlockPos from, BlockPos to)
    {
        for (BlockPos pos : BlockPos.betweenClosed(helper.absolutePos(from), helper.absolutePos(to)))
        {
            BlockState joined = WildlifeBlocks.DARK_AQUARIUM.get().joinedTo(helper.getLevel(), pos);
            helper.getLevel().setBlockAndUpdate(pos, joined);
        }
    }

    /** Clicks on the top of a block. */
    private static void use(GameTestHelper helper, ServerPlayer player, ItemStack stack, BlockPos place)
    {
        BlockPos pos = helper.absolutePos(place);
        player.setItemInHand(InteractionHand.MAIN_HAND, stack);
        player.gameMode.useItemOn(player, helper.getLevel(), stack, InteractionHand.MAIN_HAND, new BlockHitResult(Vec3.atCenterOf(pos).add(0.0, 0.5, 0.0), Direction.UP, pos, false));
    }

    private static CubeEntity cube(GameTestHelper helper, BlockPos place)
    {
        return (CubeEntity) helper.getLevel().getBlockEntity(helper.absolutePos(place));
    }

    private static int food(GameTestHelper helper, BlockPos from, BlockPos to)
    {
        int stored = 0;
        for (BlockPos pos : BlockPos.betweenClosed(helper.absolutePos(from), helper.absolutePos(to)))
            stored += helper.getLevel().getBlockEntity(pos) instanceof AquariumEntity entity ? entity.food().getCount() : 0;
        return stored;
    }

    private static ServerPlayer player(GameTestHelper helper, Vec3 place)
    {
        return place(helper, TestPlayers.join(helper), place);
    }

    private static ServerPlayer place(GameTestHelper helper, ServerPlayer player, Vec3 place)
    {
        player.setNoGravity(true);
        player.teleportTo(place.x, place.y, place.z);
        // Usually the client's answer does this.
        helper.getLevel().getChunkSource().move(player);
        return player;
    }

    /** Water with a rim of glass around it. */
    private static void fill(GameTestHelper helper)
    {
        // The world is kept from run to run, and on Forge the tanks always stand in the same place.
        fish(helper).forEach(Entity::discard);
        // A kept fish swims after food that an earlier test dropped, and does not rest.
        helper.getLevel().getEntitiesOfClass(ItemEntity.class, bounds(helper)).forEach(Entity::discard);
        // Without a player or a chunk that is kept loaded, a server stops moving animals after 300 ticks. An older
        // test world has such chunks, a new one may not.
        ChunkPos.rangeClosed(new ChunkPos(helper.absolutePos(BlockPos.ZERO)), new ChunkPos(helper.absolutePos(new BlockPos(WIDTH, 0, WIDTH))))
            .forEach(chunk -> helper.getLevel().setChunkForced(chunk.x, chunk.z, true));
        for (int x = 0; x < WIDTH; x++)
            for (int z = 0; z < WIDTH; z++)
                for (int y = 1; y <= WATER; y++)
                    helper.setBlock(new BlockPos(x, y, z), y == 1 || x == 0 || z == 0 || x == WIDTH - 1 || z == WIDTH - 1 ? Blocks.GLASS : Blocks.WATER);
        cover(helper);
    }

    /** Nothing but glass, to put small tanks into. */
    private static void glass(GameTestHelper helper)
    {
        fill(helper);
        for (int x = 1; x < WIDTH - 1; x++)
            for (int z = 1; z < WIDTH - 1; z++)
                for (int y = 2; y <= WATER; y++)
                    helper.setBlock(new BlockPos(x, y, z), Blocks.GLASS);
        Tanks.of(helper.getLevel()).forget();
    }

    private static void carve(GameTestHelper helper, BlockPos from, BlockPos to)
    {
        BlockPos.betweenClosed(from, to).forEach(pos -> helper.setBlock(pos, Blocks.WATER));
    }

    /** On Forge the tanks stand deep in the ground of a usual world, where gravel fell from above and buried fish. */
    private static void cover(GameTestHelper helper)
    {
        helper.getLevel().getEntitiesOfClass(FallingBlockEntity.class, bounds(helper).expandTowards(0.0, LID, 0.0)).forEach(Entity::discard);
        for (int x = 0; x < WIDTH; x++)
        {
            for (int z = 0; z < WIDTH; z++)
            {
                helper.setBlock(new BlockPos(x, LID, z), Blocks.GLASS);
                // Room for the heads of the players.
                helper.setBlock(new BlockPos(x, LID - 1, z), Blocks.AIR);
            }
        }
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

    private static List<WildAnimal> fish(GameTestHelper helper)
    {
        return helper.getLevel().getEntitiesOfClass(WildAnimal.class, bounds(helper), WildAnimal::isAlive);
    }
}
