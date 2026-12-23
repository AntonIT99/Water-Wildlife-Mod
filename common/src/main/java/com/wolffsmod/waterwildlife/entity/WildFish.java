package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.animation.Playback;
import com.wolffsmod.waterwildlife.biology.Activity;
import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.biology.ColourVariant;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Hunting;
import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.entity.ai.AirGoal;
import com.wolffsmod.waterwildlife.entity.ai.BaitGoal;
import com.wolffsmod.waterwildlife.entity.ai.BurrowGoal;
import com.wolffsmod.waterwildlife.entity.ai.CourtGoal;
import com.wolffsmod.waterwildlife.entity.ai.CrawlGoal;
import com.wolffsmod.waterwildlife.entity.ai.CruiseGoal;
import com.wolffsmod.waterwildlife.entity.ai.FeedGoal;
import com.wolffsmod.waterwildlife.entity.ai.FishMoveControl;
import com.wolffsmod.waterwildlife.entity.ai.FishNavigation;
import com.wolffsmod.waterwildlife.entity.ai.FleeGoal;
import com.wolffsmod.waterwildlife.entity.ai.HomeGoal;
import com.wolffsmod.waterwildlife.entity.ai.HuntGoal;
import com.wolffsmod.waterwildlife.entity.ai.LurkGoal;
import com.wolffsmod.waterwildlife.entity.ai.PaceGoal;
import com.wolffsmod.waterwildlife.entity.ai.RestGoal;
import com.wolffsmod.waterwildlife.entity.ai.ShoalGoal;
import com.wolffsmod.waterwildlife.entity.ai.SleepGoal;
import com.wolffsmod.waterwildlife.fishing.Bait;
import com.wolffsmod.waterwildlife.guide.FieldGuide;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.platform.AnimatedWaterAnimal;
import com.wolffsmod.waterwildlife.platform.StackData;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import com.wolffsmod.waterwildlife.world.Tank;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.particles.ItemParticleOption;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.sounds.SoundEvent;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.util.Mth;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.MobSpawnType;
import net.minecraft.world.entity.MoverType;
import net.minecraft.world.entity.SpawnGroupData;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.ai.control.LookControl;
import net.minecraft.world.entity.ai.navigation.PathNavigation;
import net.minecraft.world.entity.animal.Bucketable;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

/**
 * A fish that has a length of its own. Its drawn size, hitbox, health and speed all follow from that
 * length and the species' {@link FishBiology}.
 */
public abstract class WildFish extends AnimatedWaterAnimal implements Bucketable
{
    /** Part of the fleeing speed that a fast start reaches in its first moment. */
    private static final double DASH = 0.7;
    private static final String LENGTH_TAG = "Length";
    /** Under which an animal, a bucket and a spawn egg keep the name of its colour, if that is not the usual one. */
    public static final String VARIANT_TAG = "Variant";
    private static final String SATED_TAG = "Sated";
    private static final String FROM_BUCKET_TAG = "FromBucket";
    private static final String SETTLED_TAG = "Settled";
    /** Longest fish that fits into a bucket, in cm. */
    public static final double BUCKET_LENGTH = 40.0;
    /** A hunter appears as one that ate within the last day, so that not all of them strike at once. */
    private static final int LONGEST_FIRST_WAIT = 24000;
    private static final int LONGEST_UNHELD = 5;
    /** Where the jaws close, from the middle of the fish and as a share of its length. */
    private static final double MOUTH_AHEAD = 0.42;
    private static final double CENTIMETRES = 100.0;
    private static final double TICKS_PER_SECOND = 20.0;
    /** Share of its speed a fish keeps each tick. The rest is what its fins have to make up for. */
    private static final double GLIDE = 0.9;
    /** How far off a small fish is still drawn, in blocks. Vanilla would drop a perch after 9. */
    private static final double RENDER_DISTANCE = 40.0;
    private static final float SPEED_SMOOTHING = 0.25F;
    /** How far venomous spines stand out from the body, as a share of its length. */
    private static final double SPINES = 0.15;
    private static final float PRICK = 1.0F;
    /** Between two pricks by the same fish, or staying close would hurt far more than the venom. */
    private static final int PRICK_INTERVAL = 40;
    public static final double STARTLE_RADIUS = 4.0;
    /** It takes an octopus a while to have ink again. */
    private static final int INK_INTERVAL = 600;
    private static final int INK_PARTICLES = 24;
    /** The least part of an item that a fish eats. */
    private static final double SMALLEST_BITE = 0.1;
    /** How high an animal stands out of its burrow and how far it leans forward, as shares of its length: between ribbon and garden eel. */
    private static final double STANDS_OUT = 0.3;
    private static final double LEANS_OUT = 0.2;
    /** Across a porcupinefish that has blown itself up, with its spines, as a share of its length. */
    private static final double BALL = 0.82;
    /** How long it takes to calm down once the danger is over. */
    private static final int LONGEST_INFLATED = 100;
    private static final double INFLATED_SPEED = 0.35;
    private static final Posture[] POSTURES = Posture.values();

    @Nullable
    private WildFish leader;
    private int followers;
    @Nullable
    private Vec3 threat;
    private int fleeTicks;
    /**
     * What the fish swims with, apart from vanilla's movement, which only holds knockback and currents
     * here. Vanilla zeroes any speed below 0.003 blocks per tick, so a small fish could never set off.
     */
    private Vec3 momentum = Vec3.ZERO;
    /** Client only: how fast it is seen to swim, in body lengths per second. */
    private float visibleSpeed;
    /** Client only: how far it is in its movements. */
    @Nullable
    private Playback playback;
    /** Client only: {@link #showInBook()}. */
    private boolean inBook;
    private boolean moving;
    private int satedTicks;
    private int heldTicks;
    private int untilPrick;
    private int breathTicks;
    private int untilInk;
    private int inflatedTicks;
    private int strikes;
    private int catches;
    private boolean fromBucket;
    private boolean settled;
    /** The bait it has come to look at. */
    @Nullable
    private Bait bait;

    private final Keeping keeping = new Keeping(this);

    protected WildFish(EntityType<? extends WildFish> type, Level level)
    {
        super(type, level);
        this.moveControl = new FishMoveControl(this);
        // A fish looks where it swims. Vanilla's look control would level its pitch every tick.
        this.lookControl = new LookControl(this)
        {
            @Override
            public void tick()
            {}
        };
        setLength(biology().typicalLength());
        // Not saved, for a breath more or less on loading makes no difference.
        this.breathTicks = this.random.nextInt((int) (biology().breathInterval() * TICKS_PER_SECOND) + 1);
    }

    public static AttributeSupplier.Builder createAttributes()
    {
        // Speed is a multiplier on what the fish's length gives it, so effects and commands still work.
        return Mob.createMobAttributes().add(Attributes.MAX_HEALTH, 1.0).add(Attributes.MOVEMENT_SPEED, 1.0);
    }

    public abstract FishBiology biology();

    /** What the species' animations are called, up to the name of the movement. */
    protected abstract String animationPrefix();

    @Override
    protected void registerGoals()
    {
        this.goalSelector.addGoal(0, new FleeGoal(this));
        this.goalSelector.addGoal(1, new BaitGoal(this));
        if (breathesAir())
            this.goalSelector.addGoal(1, new AirGoal(this));
        boolean burrows = biology().swimStyle() == SwimStyle.BURROWING;
        if (biology().activity() != Activity.DAY_AND_NIGHT && !burrows)
            this.goalSelector.addGoal(2, new SleepGoal(this));
        if (biology().hunting() != null)
            this.goalSelector.addGoal(3, new HuntGoal(this, biology().hunting()));
        this.goalSelector.addGoal(3, new FeedGoal(this));
        // Garden eels court from burrow to burrow, without leaving them.
        if (!burrows)
            this.goalSelector.addGoal(3, new CourtGoal(this));
        // A colony is no shoal: each keeps to its own burrow.
        this.goalSelector.addGoal(4, burrows ? new BurrowGoal(this) : new ShoalGoal(this));
        if (burrows || biology().swimStyle() == SwimStyle.CRUISING)
            this.goalSelector.addGoal(5, new PaceGoal(this));
        this.goalSelector.addGoal(5, switch (biology().swimStyle())
        {
            // One that finds no ground to dig in has to swim on.
            case CRUISING, BURROWING -> new CruiseGoal(this);
            case LURKING -> new LurkGoal(this);
            case RESTING -> new RestGoal(this);
            case HOMEBOUND -> new HomeGoal(this);
            case CRAWLING -> new CrawlGoal(this);
        });
    }

    // ---- length and what follows from it

    /** Total length in cm. */
    public double length()
    {
        return syncedLength();
    }

    /** Whether its length makes it a male, in a species whose males have colours of their own. */
    public boolean isMale()
    {
        return biology().isMale(length());
    }

    /** Its colour if that is not the usual one, else null. */
    @Nullable
    public ColourVariant variant()
    {
        int number = syncedVariant();
        return number == 0 ? null : biology().variants().get(number - 1);
    }

    public void setVariant(@Nullable ColourVariant variant)
    {
        setSyncedVariant(variant == null ? 0 : biology().variants().indexOf(variant) + 1);
    }

    public double lengthInBlocks()
    {
        return length() / CENTIMETRES;
    }

    /** How much room it takes up from front to back, in blocks. */
    public double bodyLength()
    {
        return biology().body().extent() * lengthInBlocks();
    }

    public void setLength(double length)
    {
        setSyncedLength((float) biology().clampLength(length));
        if (!level().isClientSide())
        {
            var maxHealth = getAttribute(Attributes.MAX_HEALTH);
            if (maxHealth != null)
                maxHealth.setBaseValue(biology().health(length()));
            setHealth(getMaxHealth());
        }
    }

    /** Unlike {@link #setLength}, this neither heals nor hurts it. */
    void growTo(double length)
    {
        float health = getHealth() / getMaxHealth();
        setLength(length);
        setHealth(health * getMaxHealth());
    }

    @Override
    public float sizeScale()
    {
        return (float) (length() / biology().modelLength());
    }

    @Override
    public void addAdditionalSaveData(CompoundTag tag)
    {
        super.addAdditionalSaveData(tag);
        tag.putDouble(LENGTH_TAG, length());
        if (variant() != null)
            tag.putString(VARIANT_TAG, variant().name());
        if (this.satedTicks > 0)
            tag.putInt(SATED_TAG, this.satedTicks);
        if (this.fromBucket)
            tag.putBoolean(FROM_BUCKET_TAG, true);
        if (this.settled)
            tag.putBoolean(SETTLED_TAG, true);
        this.keeping.write(tag);
    }

    @Override
    public void readAdditionalSaveData(CompoundTag tag)
    {
        // The length first: it sets the maximum that the saved health is then measured against.
        if (tag.contains(LENGTH_TAG))
            setLength(tag.getDouble(LENGTH_TAG));
        setVariant(biology().variant(tag.getString(VARIANT_TAG)));
        this.satedTicks = tag.getInt(SATED_TAG);
        this.fromBucket = tag.getBoolean(FROM_BUCKET_TAG);
        this.settled = tag.getBoolean(SETTLED_TAG);
        this.keeping.read(tag);
        super.readAdditionalSaveData(tag);
    }

    @Override
    public boolean shouldRenderAtSqrDistance(double distance)
    {
        double range = RENDER_DISTANCE * getViewScale();
        return distance < range * range || super.shouldRenderAtSqrDistance(distance);
    }

    // ---- spawning

    /** Fish that spawn together are one shoal of similar size, as shoals are in nature. */
    @Override
    protected SpawnGroupData onSpawn(MobSpawnType reason, @Nullable SpawnGroupData group)
    {
        // Our spawner is not the only one: a data pack may have vanilla spawn the fish as well.
        if (reason == MobSpawnType.NATURAL || reason == MobSpawnType.CHUNK_GENERATION)
            setSettled();
        this.satedTicks = this.random.nextInt(LONGEST_FIRST_WAIT);
        // Whoever takes an egg has chosen the colour: each has one of its own.
        if (reason != MobSpawnType.SPAWN_EGG && reason != MobSpawnType.DISPENSER)
            setVariant(biology().randomVariant(this.random));
        if (group instanceof Shoal shoal)
        {
            // A giant has ordinary company.
            setLength(biology().usualLength(biology().usualLength(shoal.first.length()) * (1.0 + this.random.nextGaussian() * 0.08)));
            if (shoal.first.canLead(this))
                follow(shoal.first);
            return group;
        }
        setLength(biology().randomLength(this.random));
        return new Shoal(this);
    }

    @Override
    public int getMaxSpawnClusterSize()
    {
        return biology().maxShoal();
    }

    /** False for a fish that someone keeps: a named one, one from a bucket, or one that was made to stay. */
    public boolean isWild()
    {
        return !hasCustomName() && !isPersistenceRequired() && !requiresCustomPersistence();
    }

    /**
     * Whether it came by itself, and may leave the same way when nobody is near. Never true for a fish that
     * someone put there: with a spawn egg, a command, a spawner block or another mod.
     */
    public boolean isSettled()
    {
        return this.settled && isWild();
    }

    public void setSettled()
    {
        this.settled = true;
    }

    /** The {@link com.wolffsmod.waterwildlife.world.WildlifeSpawner} takes settled fish away, by its own distances. */
    @Override
    public boolean removeWhenFarAway(double distanceToClosestPlayer)
    {
        return false;
    }

    // ---- life in a tank

    /** What it needs and how it fares where somebody keeps it. */
    public Keeping keeping()
    {
        return this.keeping;
    }

    /** The tank it lives in and whose glass it minds, or null in open water and for a fish that came by itself. */
    @Nullable
    public Tank tank()
    {
        return this.keeping.walls();
    }

    /** It bites off a piece of something that lies in the water. */
    public void eat(ItemEntity food)
    {
        ItemStack stack = food.getItem();
        if (level() instanceof ServerLevel level)
            level.sendParticles(new ItemParticleOption(ParticleTypes.ITEM, stack.copy()), food.getX(), food.getY(0.5), food.getZ(), 4, 0.05, 0.05, 0.05, 0.02);
        playSound(SoundEvents.GENERIC_EAT, 0.3F * getSoundVolume(), 1.5F);
        // A small fish leaves most of it to the others.
        if (this.random.nextDouble() < Mth.clamp(biology().massKilograms(length()), SMALLEST_BITE, 1.0))
        {
            stack = stack.copy();
            stack.shrink(1);
            if (stack.isEmpty())
                food.discard();
            else
                food.setItem(stack);
        }
        this.keeping.feed();
        // Whoever is fed belongs to someone, however it came here.
        setPersistenceRequired();
        if (biology().hunting() != null)
            this.satedTicks = Math.max(this.satedTicks, Level.TICKS_PER_DAY);
    }

    // ---- what a player can take home

    /** A dead fish is as long as the living one was and has its colour, which its loot table cannot know. */
    @Nullable
    @Override
    public ItemEntity spawnAtLocation(ItemStack stack, float offset)
    {
        if (WildlifeItems.speciesOf(stack) != null)
            FishStacks.describe(stack, length(), variant());
        return super.spawnAtLocation(stack, offset);
    }

    @Override
    protected InteractionResult mobInteract(Player player, InteractionHand hand)
    {
        if (!player.getItemInHand(hand).is(Items.WATER_BUCKET) || !isAlive() || isCaught())
            return super.mobInteract(player, hand);
        if (length() > BUCKET_LENGTH)
        {
            if (!level().isClientSide())
                player.displayClientMessage(Component.translatable("message.waterwildlife.too_long_for_bucket"), true);
            // Not passed on, or the bucket would be emptied over the fish.
            return InteractionResult.CONSUME;
        }
        // Asked before, because the one that comes out of the bucket is no longer wild.
        boolean wild = isWild();
        boolean settledHere = isSettled();
        InteractionResult result = Bucketable.bucketMobPickup(player, hand, this).orElse(InteractionResult.PASS);
        if (settledHere && result.consumesAction() && level() instanceof ServerLevel level)
            WildlifeSpawner.of(level).taken(level, blockPosition(), species());
        if (wild && result.consumesAction() && player instanceof ServerPlayer catcher)
            FieldGuide.caught(catcher, this);
        return result;
    }

    @Override
    public void die(DamageSource source)
    {
        super.die(source);
        if (source.getEntity() instanceof ServerPlayer || WildlifeConfig.countAllDeaths())
            WildlifeSpawner.taken(this);
        if (source.getEntity() instanceof ServerPlayer killer)
            FieldGuide.killed(killer, this);
    }

    @Override
    public boolean fromBucket()
    {
        return this.fromBucket;
    }

    @Override
    public void setFromBucket(boolean fromBucket)
    {
        this.fromBucket = fromBucket;
    }

    @Override
    public boolean requiresCustomPersistence()
    {
        return this.fromBucket || super.requiresCustomPersistence();
    }

    @SuppressWarnings("deprecation")
    @Override
    public void saveToBucketTag(ItemStack stack)
    {
        Bucketable.saveDefaultDataToBucketTag(this, stack);
        StackData.updateBucketData(stack, tag ->
        {
            tag.putDouble(FishStacks.BUCKET_LENGTH, length());
            if (variant() != null)
                tag.putString(VARIANT_TAG, variant().name());
            tag.putInt(SATED_TAG, this.satedTicks);
            this.keeping.writeToBucket(tag);
        });
    }

    @SuppressWarnings("deprecation")
    @Override
    public void loadFromBucketTag(CompoundTag tag)
    {
        // A bucket from the creative inventory says nothing about its fish, which then has to be one that fits.
        setLength(tag.contains(FishStacks.BUCKET_LENGTH) ? tag.getDouble(FishStacks.BUCKET_LENGTH) : Math.min(length(), BUCKET_LENGTH));
        setVariant(biology().variant(tag.getString(VARIANT_TAG)));
        if (tag.contains(SATED_TAG))
            this.satedTicks = tag.getInt(SATED_TAG);
        this.keeping.read(tag);
        Bucketable.loadDefaultDataFromBucketTag(this, tag);
    }

    @Override
    public ItemStack getBucketItemStack()
    {
        return new ItemStack(WildlifeItems.bucket(species()));
    }

    /** The egg of its own colour. The game knows only one egg for each kind of animal. */
    @Override
    public ItemStack getPickResult()
    {
        return new ItemStack(WildlifeItems.spawnEgg(species(), variant()));
    }

    @Override
    public SoundEvent getPickupSound()
    {
        return SoundEvents.BUCKET_FILL_FISH;
    }

    public WildSpecies species()
    {
        return WildlifeEntities.speciesOf(getType());
    }

    /** The bait this fish has come for, or null once that is gone or the fish has had enough of it. */
    @Nullable
    public Bait bait()
    {
        if (this.bait != null && (threat() != null || !this.bait.holds(this)))
            this.bait = null;
        return this.bait;
    }

    public void lure(Bait newBait)
    {
        this.bait = newBait;
    }

    private record Shoal(WildFish first) implements SpawnGroupData
    {}

    // ---- shoaling

    public boolean isSolitary()
    {
        return length() >= biology().solitaryLength();
    }

    @Nullable
    public WildFish leader()
    {
        return this.leader;
    }

    public boolean hasFollowers()
    {
        return this.followers > 0;
    }

    public int shoalSize()
    {
        return this.followers + 1;
    }

    /** Whether this fish could take the other into its shoal: a free leader of about the same size. */
    public boolean canLead(WildFish other)
    {
        return other != this && isAlive() && !isCaught() && this.leader == null && !isSolitary() && !other.isSolitary() && other.getType() == getType() && shoalSize() < biology().maxShoal()
            && Math.abs(length() - other.length()) < 0.35 * Math.max(length(), other.length());
    }

    public void follow(WildFish newLeader)
    {
        leaveShoal();
        this.leader = newLeader;
        newLeader.followers++;
    }

    public void leaveShoal()
    {
        if (this.leader != null)
        {
            this.leader.followers--;
            this.leader = null;
        }
    }

    @Override
    public void remove(RemovalReason reason)
    {
        leaveShoal();
        super.remove(reason);
    }

    // ---- fear

    /** Frightens this fish and those near it: a shoal scatters as one. */
    public void startle(Vec3 from)
    {
        for (WildFish fish : level().getEntitiesOfClass(getClass(), getBoundingBox().inflate(STARTLE_RADIUS)))
            // Those in the next tank have not noticed anything.
            if (tank() == null || tank().contains(fish.blockPosition()))
                fish.frighten(from);
    }

    /** Frightens this fish alone. */
    public void frighten(Vec3 from)
    {
        this.threat = from;
        this.fleeTicks = 40 + this.random.nextInt(30);
        if (biology().body() == BodyPlan.PORCUPINEFISH && isInWater() && !isCaught())
        {
            this.inflatedTicks = this.fleeTicks + LONGEST_INFLATED;
            setPosture(Posture.INFLATED);
        }
        if (hasInk() && level() instanceof ServerLevel level)
        {
            this.untilInk = INK_INTERVAL;
            double spread = 0.2 * bodyLength();
            level.sendParticles(ParticleTypes.SQUID_INK, getX(), getY(0.5), getZ(), INK_PARTICLES, spread, spread, spread, 0.02);
            playSound(SoundEvents.SQUID_SQUIRT, getSoundVolume(), getVoicePitch());
        }
    }

    // ---- posture

    public Posture posture()
    {
        return POSTURES[syncedPosture()];
    }

    public void setPosture(Posture posture)
    {
        setSyncedPosture(posture.ordinal());
    }

    /** Whether nothing of it is to be seen, so that nobody can hit, hunt or watch it. */
    public boolean isHidden()
    {
        return posture() == Posture.HIDDEN;
    }

    @Override
    public boolean isPickable()
    {
        return !isHidden() && super.isPickable();
    }

    /** Whether it would leave a cloud of ink behind if something frightened it now. */
    public boolean hasInk()
    {
        return biology().body() == BodyPlan.OCTOPUS && this.untilInk <= 0 && isInWater();
    }

    /** Where the danger was, or null once the fish has calmed down. */
    @Nullable
    public Vec3 threat()
    {
        return this.fleeTicks > 0 ? this.threat : null;
    }

    @Override
    public boolean hurt(DamageSource source, float amount)
    {
        boolean hurt = super.hurt(source, amount);
        if (hurt && !level().isClientSide() && isInWater())
            startle(source.getSourcePosition() != null ? source.getSourcePosition() : position());
        // A weapon keeps the spines at a distance, a bare hand does not.
        if (hurt && source.getDirectEntity() instanceof Player player && player.getMainHandItem().isEmpty())
            prick(player);
        return hurt;
    }

    // ---- venom

    /** The game calls this for everything within a block of the player, which is not yet a touch. */
    @Override
    public void playerTouch(Player player)
    {
        super.playerTouch(player);
        if (biology().venom() != FishBiology.NOT_VENOMOUS && getBoundingBox().inflate(SPINES * lengthInBlocks()).intersects(player.getBoundingBox()))
            prick(player);
    }

    private void prick(Player player)
    {
        if (biology().venom() == FishBiology.NOT_VENOMOUS || level().isClientSide() || this.untilPrick > 0 || !player.hurt(damageSources().mobAttack(this), PRICK))
            return;
        this.untilPrick = PRICK_INTERVAL;
        player.addEffect(new MobEffectInstance(MobEffects.POISON, (int) (biology().venom() * TICKS_PER_SECOND)), this);
    }

    // ---- hunting

    public boolean isHungry()
    {
        return this.satedTicks <= 0;
    }

    /** What is left of the last meal, in ticks. */
    public int satedTicks()
    {
        return this.satedTicks;
    }

    /** Whether it has its eye on a prey, or already in its mouth. */
    public boolean isHunting()
    {
        return this.goalSelector.getAvailableGoals().stream().anyMatch(goal -> goal.isRunning() && goal.getGoal() instanceof HuntGoal);
    }

    public void eat(WildFish prey, Hunting hunting)
    {
        this.satedTicks = hunting.satedTicks(biology().massKilograms(length()), prey.biology().massKilograms(prey.length()));
        this.keeping.feed();
    }

    /** Whether a hunter has it in its mouth. */
    public boolean isCaught()
    {
        return this.heldTicks > 0;
    }

    /** Has to be called every tick by the hunter: should that die or vanish, its prey comes free by itself. */
    public void hold()
    {
        if (!isCaught())
        {
            leaveShoal();
            getNavigation().stop();
            setPosture(Posture.FREE);
        }
        this.momentum = Vec3.ZERO;
        this.heldTicks = LONGEST_UNHELD;
    }

    public void release()
    {
        this.heldTicks = 0;
    }

    @Override
    protected boolean isImmobile()
    {
        return isCaught() || super.isImmobile();
    }

    @Override
    public boolean isPushable()
    {
        return !isCaught() && !posture().isInBurrow() && super.isPushable();
    }

    /** Else prey and hunter would push each other away as long as the one is in the other's mouth. */
    @Override
    protected void pushEntities()
    {
        if (!isCaught())
            super.pushEntities();
    }

    public void countStrike()
    {
        this.strikes++;
    }

    public void countCatch()
    {
        this.catches++;
    }

    public int strikes()
    {
        return this.strikes;
    }

    public int catches()
    {
        return this.catches;
    }

    /** Where the fish points. */
    public Vec3 heading()
    {
        return Vec3.directionFromRotation(getXRot(), getYRot());
    }

    /** Where its jaws close. */
    public Vec3 mouth()
    {
        return position().add(0.0, biology().mouthHeight() * lengthInBlocks(), 0.0).add(heading().scale(MOUTH_AHEAD * lengthInBlocks()));
    }

    /** A fast start: at once most of the fleeing speed, where swimming takes a second to build it up. */
    public void dash(Vec3 way)
    {
        this.momentum = way.normalize().scale(DASH * biology().burstSpeed() * lengthInBlocks() / TICKS_PER_SECOND);
    }

    // ---- breath

    public boolean breathesAir()
    {
        return biology().breathInterval() != FishBiology.BREATHES_WATER;
    }

    public boolean needsAir()
    {
        return breathesAir() && this.breathTicks <= 0;
    }

    /** Lasts for four to six fifths of the usual time, or animals that came together would all rise at once. */
    public void breathe()
    {
        this.breathTicks = (int) (biology().breathInterval() * TICKS_PER_SECOND * (0.8 + 0.4 * this.random.nextDouble()));
    }

    /** For the game tests, which cannot wait for minutes. */
    public void runOutOfAir()
    {
        this.breathTicks = 0;
    }

    // ---- movement

    @Override
    protected PathNavigation createNavigation(Level level)
    {
        return new FishNavigation(this, level);
    }

    /** The push that makes the fish swim at this multiple of its cruising speed. */
    public float thrust(double speed)
    {
        double blocksPerTick = biology().cruiseSpeed() * lengthInBlocks() / TICKS_PER_SECOND;
        double hindrance = posture() == Posture.INFLATED ? INFLATED_SPEED : 1.0;
        return (float) (blocksPerTick * speed * hindrance * getAttributeValue(Attributes.MOVEMENT_SPEED) * (1.0 - GLIDE));
    }

    /** Fleeing speed as a multiple of cruising speed. */
    public double burst()
    {
        return biology().burstSpeed() / biology().cruiseSpeed();
    }

    @Override
    public void travel(Vec3 input)
    {
        if (posture().isInBurrow())
        {
            // Neither a current nor a blow moves it from there.
            this.momentum = Vec3.ZERO;
            setDeltaMovement(Vec3.ZERO);
        }
        else if (isEffectiveAi() && isInWater())
        {
            float yaw = getYRot() * Mth.DEG_TO_RAD;
            Vec3 push = new Vec3(-Mth.sin(yaw) * input.z, input.y, Mth.cos(yaw) * input.z).scale(getSpeed());
            this.momentum = this.momentum.scale(GLIDE).add(push);
            move(MoverType.SELF, getDeltaMovement().add(this.momentum));
            setDeltaMovement(getDeltaMovement().scale(GLIDE));
        }
        else
        {
            this.momentum = Vec3.ZERO;
            super.travel(input);
        }
    }

    @Override
    public void aiStep()
    {
        if (this.fleeTicks > 0)
            this.fleeTicks--;
        if (this.satedTicks > 0)
            this.satedTicks--;
        if (this.heldTicks > 0)
            this.heldTicks--;
        if (this.untilPrick > 0)
            this.untilPrick--;
        if (this.breathTicks > 0)
            this.breathTicks--;
        if (this.untilInk > 0)
            this.untilInk--;
        if (level() instanceof ServerLevel level)
            this.keeping.tick(level);
        if (this.inflatedTicks > 0 && --this.inflatedTicks == 0)
            setPosture(Posture.FREE);
        if (biology().body() != BodyPlan.OCTOPUS && !isInWater() && onGround() && this.verticalCollision && !isNoAi())
        {
            setDeltaMovement(getDeltaMovement().add((this.random.nextFloat() * 2.0F - 1.0F) * 0.05F, 0.3, (this.random.nextFloat() * 2.0F - 1.0F) * 0.05F));
            setOnGround(false);
            this.hasImpulse = true;
            playSound(SoundEvents.COD_FLOP, getSoundVolume(), getVoicePitch());
        }
        super.aiStep();
    }

    /**
     * What can be hit: as long and as narrow as the fish and turned with it, as far as a box along the
     * axes can be. Vanilla's is square: a pike would stick out of it at both ends and leave empty water
     * beside it.
     */
    @Override
    protected AABB makeBoundingBox()
    {
        if (this.moving)
            return getDimensions(getPose()).makeBoundingBox(position());
        Posture posture = posture();
        if (posture == Posture.INFLATED)
            return AABB.ofSize(position().add(0.0, 0.5 * BALL * lengthInBlocks(), 0.0), BALL * lengthInBlocks(), BALL * lengthInBlocks(), BALL * lengthInBlocks());
        if (posture.isInBurrow())
        {
            Vec3 middle = position().add(Vec3.directionFromRotation(0.0F, getYRot()).scale(0.5 * LEANS_OUT * lengthInBlocks()));
            double across = 1.2 * LEANS_OUT * lengthInBlocks();
            return AABB.ofSize(middle.add(0.0, 0.5 * STANDS_OUT * lengthInBlocks(), 0.0), across, STANDS_OUT * lengthInBlocks(), across);
        }
        double length = bodyLength();
        double width = lengthInBlocks() * biology().bodyWidth();
        double yaw = getYRot() * Mth.DEG_TO_RAD;
        double halfX = Math.max(width, length * Math.abs(Math.sin(yaw))) / 2.0;
        double halfZ = Math.max(width, length * Math.abs(Math.cos(yaw))) / 2.0;
        return new AABB(getX() - halfX, getY(), getZ() - halfZ, getX() + halfX, getY() + getBbHeight(), getZ() + halfZ);
    }

    /**
     * Moves with the square box of its type. The long one grows into the bank when the fish turns, and a
     * box that is already inside a block is not stopped by it.
     */
    @Override
    public void move(MoverType type, Vec3 way)
    {
        this.moving = true;
        setBoundingBox(makeBoundingBox());
        super.move(type, way);
        this.moving = false;
        setBoundingBox(makeBoundingBox());
    }

    @Override
    public void tick()
    {
        super.tick();
        // Moving renews the box, turning on the spot does not.
        setBoundingBox(makeBoundingBox());
        if (level().isClientSide())
        {
            double moved = Math.sqrt(Mth.square(getX() - this.xo) + Mth.square(getY() - this.yo) + Mth.square(getZ() - this.zo));
            this.visibleSpeed += (float) (moved * TICKS_PER_SECOND / lengthInBlocks() - this.visibleSpeed) * SPEED_SMOOTHING;
        }
    }

    /** For a picture in the field guide, which is in no water and yet should not look stranded. */
    public void showInBook()
    {
        this.inBook = true;
    }

    public float visibleSpeed()
    {
        return this.visibleSpeed;
    }

    /** Chosen by what the fish is seen to do, so it needs no messages from the server. */
    @Override
    public String currentAnimation()
    {
        String movement;
        if (this.inBook)
            movement = biology().swimStyle().liesInWait() ? "idle" : "swim";
        else if (!isInWater())
            movement = "flop";
        else if (posture() != Posture.FREE)
            movement = switch (posture())
            {
                case PEERING -> "burrow";
                case HIDDEN -> "hide";
                default -> "puffed";
            };
        else if (this.visibleSpeed > biology().cruiseSpeed() * 3.0)
            movement = "dart";
        else
            movement = this.visibleSpeed > biology().cruiseSpeed() * 0.3 ? "swim" : "idle";
        return animationPrefix() + movement;
    }

    @Nullable
    @Override
    public String openMouthAnimation()
    {
        return biology().hunting() != null || breathesAir() ? animationPrefix() + "gape" : null;
    }

    /** Made when first drawn, because only by then a client knows the fish by the id the server gave it. */
    public Playback playback()
    {
        if (this.playback == null)
            this.playback = new Playback(getId());
        return this.playback;
    }

    // ---- sound: vanilla's fish sounds, quieter for a small animal

    @Override
    protected float getSoundVolume()
    {
        return (float) Mth.clamp(lengthInBlocks(), 0.1, 1.0);
    }

    @Override
    protected SoundEvent getHurtSound(DamageSource source)
    {
        return biology().body() == BodyPlan.OCTOPUS ? SoundEvents.SQUID_HURT : SoundEvents.COD_HURT;
    }

    @Override
    protected SoundEvent getDeathSound()
    {
        return biology().body() == BodyPlan.OCTOPUS ? SoundEvents.SQUID_DEATH : SoundEvents.COD_DEATH;
    }

    @Override
    protected SoundEvent getSwimSound()
    {
        return SoundEvents.FISH_SWIM;
    }

    @Override
    protected void playStepSound(BlockPos pos, BlockState state)
    {}
}
