package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.animation.Playback;
import com.wolffsmod.waterwildlife.biology.Blow;
import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.biology.ColourVariant;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Hunting;
import com.wolffsmod.waterwildlife.biology.Stun;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.entity.ai.HuntGoal;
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

import net.minecraft.core.particles.ItemParticleOption;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.sounds.SoundEvent;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.util.Mth;
import net.minecraft.world.Difficulty;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.MobSpawnType;
import net.minecraft.world.entity.MoverType;
import net.minecraft.world.entity.SpawnGroupData;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.animal.Bucketable;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

/**
 * An animal that has a length of its own. Its drawn size, hitbox, health and speed all follow from that length and the
 * species' {@link FishBiology}. Here is what all of them share, whether they swim or walk: size, colour, life in a tank, the
 * bucket, fear, food and what others see of them. How they get about is up to the kinds of animals below it.
 */
public abstract class WildAnimal extends AnimatedWaterAnimal implements Bucketable
{
    private static final String LENGTH_TAG = "Length";
    /** Under which an animal, a bucket and a spawn egg keep the name of its colour, if that is not the usual one. */
    public static final String VARIANT_TAG = "Variant";
    private static final String SATED_TAG = "Sated";
    private static final String FROM_BUCKET_TAG = "FromBucket";
    private static final String SETTLED_TAG = "Settled";
    private static final String ATTENDANCE_TAG = "Attends";
    /** Longest animal that fits into a bucket, in cm. */
    public static final double BUCKET_LENGTH = 40.0;
    /** A hunter appears as one that ate within the last day, so that not all of them strike at once. */
    private static final int LONGEST_FIRST_WAIT = 24000;
    /** Between two fish from the same bait ball. An estimate, so that the ball lasts as long as its time. */
    private static final int SHORTEST_WAIT_AT_FEAST = 200;
    private static final int LONGEST_WAIT_AT_FEAST = 700;
    private static final int LONGEST_UNHELD = 5;
    /** So much longer its breath lasts while it rests. An estimate: sleeping sea turtles stay down for hours, fish that breathe air a little longer. */
    private static final int CALM = 3;
    private static final double CENTIMETRES = 100.0;
    protected static final double TICKS_PER_SECOND = 20.0;
    /** How far off a small fish is still drawn, in blocks. Vanilla would drop a perch after 9. */
    private static final double RENDER_DISTANCE = 40.0;
    private static final float SPEED_SMOOTHING = 0.25F;
    /** How far spines stand out from the body, as a share of its length. */
    private static final double SPINES = 0.15;
    private static final float PRICK = 1.0F;
    /** Between two pricks by the same animal, or staying close would hurt far more than the venom. */
    private static final int PRICK_INTERVAL = 40;
    /** From so far away whoever strikes an electric fish in the water feels it, in blocks. */
    private static final double SHOCK_RANGE = 3.0;
    /** How long the muscles of whoever got a shock fail, in ticks. */
    private static final int CRAMP = 40;
    private static final int SPARKS = 12;
    public static final double STARTLE_RADIUS = 4.0;
    /** The least part of an item that it eats. */
    private static final double SMALLEST_BITE = 0.1;
    private static final Posture[] POSTURES = Posture.values();
    private static final int MOST_PARTS = 8;
    /** How thick a very long animal still is at the end of its tail, as a share of its greatest width. */
    private static final double TAIL = 0.3;
    /** How far fins and flukes reach out beyond the body, as a share of its length. For drawing only. */
    private static final double FINS = 0.15;
    /** How far the legs and claws of a crab reach beyond its box at most, in widths of its shell. For drawing only. */
    private static final double LEGS_OF_CRAB = 2.5;
    /** Tells the clients that a whale breathes out. Vanilla's own numbers end well below. */
    private static final byte BLOW_EVENT = 100;
    private static final int BLOW_TICKS = 14;
    /** Particles per tick for each block that the blow rises. */
    private static final double DROPLETS = 2.5;
    /** Blocks that most particles of a cloud cover for every block per tick they start with: they lose a twenty-fifth of their speed each tick, and vanish after about 25. */
    private static final double DRIFT = 15.0;

    @Nullable
    private Vec3 threat;
    private int fleeTicks;
    /** Client only: how fast it is seen to move, in body lengths per second. */
    private float visibleSpeed;
    /** Client only: how far it is in its movements. */
    @Nullable
    private Playback playback;

    /** Client only: {@link #showInBook()}. */
    private boolean inBook;
    @Nullable
    private String shownMovement;

    private boolean moving;
    private int satedTicks;
    private int heldTicks;
    private int untilPrick;
    private int stunnedTicks;
    private int breathTicks;
    /** Client only: for how long its breath still leaves the blowhole. */
    private int blowTicks;
    private int strikes;
    private int catches;
    private boolean fromBucket;
    private boolean settled;
    /** Null for all that did not come for an event. */
    @Nullable
    private Attendance attendance;
    private final Keeping keeping = new Keeping(this);

    protected WildAnimal(EntityType<? extends WildAnimal> type, Level level)
    {
        super(type, level);
        if (biology().isHuge())
            createParts(Mth.clamp((int) Math.round(biology().body().extent() / biology().bodyWidth()), 3, MOST_PARTS));
        setLength(biology().typicalLength());
        // Not saved, for a breath more or less on loading makes no difference.
        this.breathTicks = this.random.nextInt((int) (biology().breathInterval() * TICKS_PER_SECOND) + 1);
    }

    public static AttributeSupplier.Builder createAttributes()
    {
        // Speed is a multiplier on what the animal's length gives it, so effects and commands still work.
        return Mob.createMobAttributes().add(Attributes.MAX_HEALTH, 1.0).add(Attributes.MOVEMENT_SPEED, 1.0);
    }

    public abstract FishBiology biology();

    /** What the species' animations are called, up to the name of the movement. */
    protected abstract String animationPrefix();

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

    /** Whether it still has the colours of the young, in a species where they have some of their own. */
    public boolean isYoung()
    {
        return biology().isYoung(length());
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

    /** Whether it swims only where the water has room for its whole body, and not just for the box in its middle. */
    public boolean needsOpenWater()
    {
        return biology().isHuge() || species().habitat().room() > 0;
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
        if (this.attendance != null)
            tag.put(ATTENDANCE_TAG, this.attendance.write());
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
        this.attendance = tag.contains(ATTENDANCE_TAG) ? Attendance.read(tag.getCompound(ATTENDANCE_TAG)) : null;
        this.keeping.read(tag);
        super.readAdditionalSaveData(tag);
    }

    @Override
    public boolean shouldRenderAtSqrDistance(double distance)
    {
        double range = RENDER_DISTANCE * getViewScale();
        return distance < range * range || super.shouldRenderAtSqrDistance(distance);
    }

    public boolean isSolitary()
    {
        return length() >= biology().solitaryLength();
    }

    // ---- spawning

    /** Animals that spawn together are of similar size, as in nature. */
    @Override
    protected SpawnGroupData onSpawn(MobSpawnType reason, @Nullable SpawnGroupData group)
    {
        // Our spawner is not the only one: a data pack may have vanilla spawn it as well.
        if (reason == MobSpawnType.NATURAL || reason == MobSpawnType.CHUNK_GENERATION)
            setSettled();
        this.satedTicks = this.random.nextInt(LONGEST_FIRST_WAIT);
        // Whoever takes an egg has chosen the colour: each has one of its own.
        if (reason != MobSpawnType.SPAWN_EGG && reason != MobSpawnType.DISPENSER)
            setVariant(biology().randomVariant(this.random));
        // Young in colours of their own live here and there among the others.
        boolean young = biology().isBornYoung(this.random);
        if (group instanceof Group company)
        {
            // A giant has ordinary company, and so has a young one.
            double similar = company.first.isYoung() ? biology().randomLength(this.random) : biology().usualLength(company.first.length()) * (1.0 + this.random.nextGaussian() * 0.08);
            setLength(young ? biology().randomYoungLength(this.random) : biology().usualLength(similar));
            join(company.first);
            return group;
        }
        setLength(young ? biology().randomYoungLength(this.random) : biology().randomLength(this.random));
        return new Group(this);
    }

    /** Called for each but the first of a group that appears together, to let it stay with that one. */
    protected void join(WildAnimal first)
    {}

    private record Group(WildAnimal first) implements SpawnGroupData
    {}

    @Override
    public int getMaxSpawnClusterSize()
    {
        return biology().maxShoal();
    }

    /** False for one that someone keeps: a named one, one from a bucket, or one that was made to stay. */
    public boolean isWild()
    {
        return !hasCustomName() && !isPersistenceRequired() && !requiresCustomPersistence();
    }

    /**
     * Whether it came by itself, and may leave the same way when nobody is near. Never true for one that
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

    /** The event it came for, or null. Once it is kept or named, it has nothing to do with it any more. */
    @Nullable
    public Attendance attendance()
    {
        return this.attendance != null && isSettled() ? this.attendance : null;
    }

    public void attend(Attendance event)
    {
        this.attendance = event;
    }

    /** The {@link com.wolffsmod.waterwildlife.world.WildlifeSpawner} takes settled animals away, by its own distances. */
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

    /** The tank it lives in and whose glass it minds, or null in open water and for one that came by itself. */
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
        // A small one leaves most of it to the others.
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

    /** A dead one is as long as the living one was and has its colour, which its loot table cannot know. */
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
            // Not passed on, or the bucket would be emptied over the animal.
            return InteractionResult.CONSUME;
        }
        // Asked before, because the one that comes out of the bucket is no longer wild.
        boolean wild = isWild();
        boolean settledHere = isSettled();
        Attendance event = attendance();
        InteractionResult result = Bucketable.bucketMobPickup(player, hand, this).orElse(InteractionResult.PASS);
        if (settledHere && result.consumesAction() && level() instanceof ServerLevel level)
            WildlifeSpawner.of(level).taken(level, blockPosition(), species(), event);
        if (wild && result.consumesAction() && player instanceof ServerPlayer catcher)
            FieldGuide.caught(catcher, this);
        return result;
    }

    @Override
    public void die(DamageSource source)
    {
        super.die(source);
        if (source.getEntity() instanceof ServerPlayer || WildlifeConfig.countAllDeaths() || attendance() != null)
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
        // A bucket from the creative inventory says nothing about what is in it, which then has to be one that fits.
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

    // ---- fear

    /** Frightens this animal and those near it: a shoal scatters as one. */
    public void startle(Vec3 from)
    {
        for (WildAnimal fish : level().getEntitiesOfClass(getClass(), getBoundingBox().inflate(biology().isHuge() ? 2.0 * lengthInBlocks() : STARTLE_RADIUS)))
            // Those in the next tank have not noticed anything. It has itself, also on the bank beside its water.
            if (fish == this || tank() == null || tank().contains(fish.blockPosition()))
                fish.frighten(from);
    }

    /** Frightens this animal alone. */
    public void frighten(Vec3 from)
    {
        this.threat = from;
        // It takes tonnes a while to gather speed.
        this.fleeTicks = (40 + this.random.nextInt(30)) * (biology().isHuge() ? 4 : 1);
    }

    /** How long it will still be afraid, in ticks. */
    protected int fearTicks()
    {
        return this.fleeTicks;
    }

    /** Where the danger was, or null once it has calmed down. */
    @Nullable
    public Vec3 threat()
    {
        return this.fleeTicks > 0 ? this.threat : null;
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
        // Its parts are, all along its body.
        return !isMultipartEntity() && canBeTouched();
    }

    @Override
    public boolean canBeTouched()
    {
        return !isHidden() && super.isPickable();
    }

    @Override
    public boolean hurt(DamageSource source, float amount)
    {
        boolean hurt = super.hurt(source, amount);
        if (hurt && !level().isClientSide() && isInItsElement())
            startle(source.getSourcePosition() != null ? source.getSourcePosition() : position());
        // A weapon keeps the spines at a distance, a bare hand does not.
        if (hurt && source.getDirectEntity() instanceof Player player && player.getMainHandItem().isEmpty())
            prick(player);
        // Water conducts, so that a sword is no help here.
        if (hurt && source.getDirectEntity() instanceof LivingEntity attacker && attacker.distanceTo(this) < SHOCK_RANGE)
            shock(attacker);
        return hurt;
    }

    /** Whether it can move here as its kind does. */
    public boolean isInItsElement()
    {
        return isInWater();
    }

    // ---- spines and venom

    /** The game calls this for everything within a block of the player, which is not yet a touch. */
    @Override
    public void playerTouch(Player player)
    {
        super.playerTouch(player);
        if (biology().stun() != null && getBoundingBox().intersects(player.getBoundingBox()))
            shock(player);
        if (hasSpines() && getBoundingBox().inflate(SPINES * lengthInBlocks()).intersects(player.getBoundingBox()) && (biology().body() != BodyPlan.RAY || isUnderFoot(player))
            && !(biology().body().isSpiny() && isShod(player)))
            prick(player);
    }

    private boolean hasSpines()
    {
        return biology().venom() != FishBiology.NOT_VENOMOUS && !biology().bitesWithVenom() || biology().body().isSpiny();
    }

    /**
     * A ray lets itself be touched. It strikes with its tail at what comes down on its back. Starfish and urchins do not get out of the way of feet, and the feet
     * of whoever walks over the bottom are no higher than they are.
     */
    private boolean isUnderFoot(Player player)
    {
        return player.getY() >= getY() + 0.5 * getBbHeight();
    }

    /** Soles keep out spines that are only sharp. */
    private static boolean isShod(Player player)
    {
        return !player.getItemBySlot(EquipmentSlot.FEET).isEmpty();
    }

    private void prick(Player player)
    {
        if (!hasSpines() || level().isClientSide() || this.untilPrick > 0)
            return;
        float harm = biology().body().isSpiny() ? (float) WildlifeConfig.urchinSpines() : PRICK;
        if (harm <= 0.0F || !player.hurt(damageSources().mobAttack(this), harm))
            return;
        this.untilPrick = PRICK_INTERVAL;
        if (biology().venom() == FishBiology.NOT_VENOMOUS)
            return;
        player.addEffect(new MobEffectInstance(MobEffects.POISON, (int) (biology().venom() * TICKS_PER_SECOND)), this);
    }

    /** What the bite of a snake does beyond the wound: the venom of sea snakes makes the muscles fail. */
    public void envenom(LivingEntity bitten)
    {
        if (!biology().bitesWithVenom())
            return;
        int ticks = (int) (biology().venom() * TICKS_PER_SECOND);
        bitten.addEffect(new MobEffectInstance(MobEffects.POISON, ticks), this);
        bitten.addEffect(new MobEffectInstance(MobEffects.MOVEMENT_SLOWDOWN, 2 * ticks), this);
        bitten.addEffect(new MobEffectInstance(MobEffects.WEAKNESS, 4 * ticks), this);
    }

    // ---- shocks and blows

    /** Whether the player lets animals bite and shock in this world. */
    public boolean mayHarm()
    {
        return WildlifeConfig.animalsBite() && level().getDifficulty() != Difficulty.PEACEFUL;
    }

    /** Defends itself with its electric organs, if it has any. The organs need a while to recover. */
    private void shock(LivingEntity other)
    {
        Stun stun = biology().stun();
        if (stun == null || stun.means() != Stun.Means.SHOCK || level().isClientSide() || this.untilPrick > 0 || !isAlive() || isCaught() || !isInWater() || !other.isInWater() || !mayHarm())
            return;
        this.untilPrick = PRICK_INTERVAL;
        double harm = stun.harm(length() / biology().typicalLength()) * WildlifeConfig.biteStrength();
        if (!other.hurt(damageSources().mobAttack(this), (float) harm))
            return;
        showStun(other.getBoundingBox().getCenter());
        if (other instanceof WildAnimal animal)
            animal.stun(stun.seconds());
        else
        {
            other.addEffect(new MobEffectInstance(MobEffects.MOVEMENT_SLOWDOWN, CRAMP, 3), this);
            other.addEffect(new MobEffectInstance(MobEffects.WEAKNESS, CRAMP), this);
        }
    }

    /** For all to see and hear where it stuns something. */
    public void showStun(Vec3 at)
    {
        if (biology().stun() == null || !(level() instanceof ServerLevel level))
            return;
        Stun.Means means = biology().stun().means();
        boolean electric = means == Stun.Means.SHOCK;
        double spread = electric ? 0.25 * lengthInBlocks() : 0.1 * lengthInBlocks();
        // The bubbles of the game are larger than a shrimp's claw, and more than a few would hide the whole animal.
        int amount = electric ? SPARKS : means == Stun.Means.CLAW ? SPARKS / 4 : 4 * SPARKS;
        level.sendParticles(electric ? ParticleTypes.ELECTRIC_SPARK : ParticleTypes.BUBBLE, at.x, at.y, at.z, amount, spread, spread, spread, 0.1);
        if (electric)
            playSound(SoundEvents.REDSTONE_TORCH_BURNOUT, 0.3F, 1.8F);
        else if (means == Stun.Means.CLAW)
            playSound(SoundEvents.BONE_BLOCK_HIT, 0.6F, 1.8F);
        else
            playSound(SoundEvents.DOLPHIN_SPLASH, 1.0F, 0.6F);
    }

    /** It cannot move for so many seconds. */
    public void stun(double seconds)
    {
        this.stunnedTicks = Math.max(this.stunnedTicks, (int) (seconds * TICKS_PER_SECOND));
        halt();
        // The game stops a helpless animal's swimming ahead by itself, but not its rising and sinking.
        setYya(0.0F);
    }

    public boolean isStunned()
    {
        return this.stunnedTicks > 0;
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

    public void eat(WildAnimal prey, Hunting hunting)
    {
        this.satedTicks = hunting.satedTicks(biology().massKilograms(length()), prey.biology().massKilograms(prey.length()));
        Attendance event = attendance();
        // Where there is plenty, one does not wait for the last bite to go down.
        if (event != null && event.event() == WaterEvent.BAIT_BALL)
            this.satedTicks = this.random.nextIntBetweenInclusive(SHORTEST_WAIT_AT_FEAST, LONGEST_WAIT_AT_FEAST);
        if (prey.attendance() != null)
            WildlifeSpawner.taken(prey);
        this.keeping.feed();
    }

    /** After a meal that is no whole animal. */
    public void fill(int ticks)
    {
        this.satedTicks = ticks;
        this.keeping.feed();
    }

    /** Makes it hungry again sooner. */
    public void digest(int ticks)
    {
        this.satedTicks = Math.max(0, this.satedTicks - ticks);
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
            getNavigation().stop();
            setPosture(Posture.FREE);
        }
        this.heldTicks = LONGEST_UNHELD;
    }

    public void release()
    {
        this.heldTicks = 0;
    }

    @Override
    protected boolean isImmobile()
    {
        return isCaught() || isStunned() || isHoldingOn() || super.isImmobile();
    }

    // ---- those that hold on to it, see Grip

    /** By how many degrees it lies on its side, for drawing. */
    public float roll()
    {
        return 0.0F;
    }

    /** Whether it lets a larger animal carry it. */
    public boolean isHoldingOn()
    {
        return getVehicle() instanceof WildAnimal;
    }

    @Override
    protected boolean canAddPassenger(Entity guest)
    {
        return guest instanceof WildFish fish && fish.grip() != null ? Grip.hasPlaceFor(this, fish) : super.canAddPassenger(guest);
    }

    /** Nobody steers it. The game would take the first of them for its rider and stop its own swimming. */
    @Nullable
    @Override
    public LivingEntity getControllingPassenger()
    {
        return null;
    }

    @Override
    protected void positionRider(Entity guest, Entity.MoveFunction move)
    {
        if (guest instanceof WildFish fish && fish.grip() != null)
            fish.grip().follow(move, this);
        else
            super.positionRider(guest, move);
    }

    /** The game would put it on its back. */
    @Override
    public Vec3 getDismountLocationForPassenger(LivingEntity guest)
    {
        return guest instanceof WildFish && !level().noCollision(guest) ? position() : guest.position();
    }

    /** What creeps holds on to the rock with its tube feet. Else a hunter would push an urchin along in front of its mouth. */
    @Override
    public boolean isPushable()
    {
        return !isCaught() && !isHoldingOn() && !posture().isFixed() && posture() != Posture.LEAPING && !biology().body().creeps() && super.isPushable();
    }

    /** Else prey and hunter would push each other away as long as the one is in the other's mouth. */
    @Override
    protected void pushEntities()
    {
        if (!isCaught() && !isHoldingOn() && posture() != Posture.LEAPING && !biology().body().creeps())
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

    /** Where it points. */
    public Vec3 heading()
    {
        return Vec3.directionFromRotation(getXRot(), getYRot());
    }

    /** Where its jaws close. */
    public Vec3 mouth()
    {
        return position().add(0.0, biology().mouthHeight() * lengthInBlocks(), 0.0).add(heading().scale(biology().body().mouthAhead() * lengthInBlocks()));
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

    /** Where a whale breathes, or the mouth of all others. */
    public Vec3 blowhole()
    {
        Blow blow = biology().blow();
        return blow == null ? mouth() : position().add(0.0, blow.up() * lengthInBlocks(), 0.0).add(heading().scale(blow.ahead() * lengthInBlocks()));
    }

    /** Breathes out for all to see and hear. */
    public void blow()
    {
        level().broadcastEntityEvent(this, BLOW_EVENT);
        playSound(SoundEvents.PLAYER_BREATH, 2.0F, 0.5F);
        playSound(SoundEvents.FISHING_BOBBER_SPLASH, 0.6F, 0.5F);
    }

    @Override
    public void handleEntityEvent(byte event)
    {
        if (event == BLOW_EVENT)
            this.blowTicks = BLOW_TICKS;
        else
            super.handleEntityEvent(event);
    }

    /** The cloud above a whale, dense at first and thinner as the lungs empty. Drawn from farther away than other particles, as it is what one looks out for. */
    private void showBlow(Blow blow)
    {
        Vec3 from = blowhole();
        Vec3 ahead = Vec3.directionFromRotation(0.0F, getYRot());
        Vec3 way = blow.slanted() ? ahead.add(ahead.z, 0.0, -ahead.x).normalize().add(0.0, 1.0, 0.0).normalize() : new Vec3(0.0, 1.0, 0.0);
        double height = blow.height() * sizeScale();
        double fastest = height / DRIFT * this.blowTicks / BLOW_TICKS;
        for (int i = 0; i < DROPLETS * height; i++)
        {
            double speed = fastest * (0.2 + 0.8 * this.random.nextDouble());
            Vec3 drift = way.scale(speed).add(new Vec3(this.random.nextGaussian(), this.random.nextGaussian(), this.random.nextGaussian()).scale(0.1 * speed));
            level().addParticle(ParticleTypes.CLOUD, true, from.x, from.y, from.z, drift.x, drift.y, drift.z);
        }
    }

    // ---- movement

    /** A fast start in this direction. */
    public abstract void dash(Vec3 way);

    /** Sends it to this place at a multiple of its unhurried speed, around what is in between if its kind finds ways. */
    public abstract void goTo(Vec3 place, double speed);

    /** Lets it come to rest where it is. */
    public abstract void halt();

    /** Fleeing speed as a multiple of cruising speed. */
    public double burst()
    {
        return biology().burstSpeed() / biology().cruiseSpeed();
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
        if (this.stunnedTicks > 0)
            this.stunnedTicks--;
        if (this.breathTicks > 0 && (this.tickCount % CALM == 0 || !biology().activity().isResting(level())))
            this.breathTicks--;
        if (level() instanceof ServerLevel level)
            this.keeping.tick(level);
        super.aiStep();
    }

    @Override
    protected AABB makeBoundingBox()
    {
        // Vanilla's has the size at hand. To ask for it anew three times a tick was a tenth of what an animal costs.
        // A very long one always keeps the small box: its parts are hit in its place, and the game looks at every block of water inside the box.
        return this.moving || biology().isHuge() ? super.makeBoundingBox() : outline();
    }

    /**
     * What can be hit: as long and as narrow as the animal and turned with it, as far as a box along the
     * axes can be. Vanilla's is square: a pike would stick out of it at both ends and leave empty water
     * beside it.
     */
    protected AABB outline()
    {
        double length = bodyLength();
        double width = lengthInBlocks() * biology().bodyWidth();
        double yaw = getYRot() * Mth.DEG_TO_RAD;
        double halfX = Math.max(width, length * Math.abs(Math.sin(yaw))) / 2.0;
        double halfZ = Math.max(width, length * Math.abs(Math.cos(yaw))) / 2.0;
        return new AABB(getX() - halfX, getY(), getZ() - halfZ, getX() + halfX, getY() + getBbHeight(), getZ() + halfZ);
    }

    /** Its own box is but the middle of a very long one, or of a crab with long legs and claws, which would vanish as soon as that is off the screen. */
    @Override
    public AABB getBoundingBoxForCulling()
    {
        if (biology().body() == BodyPlan.CRAB)
            return super.getBoundingBoxForCulling().inflate(LEGS_OF_CRAB * lengthInBlocks());
        if (!biology().isHuge())
            return super.getBoundingBoxForCulling();
        double fins = FINS * lengthInBlocks();
        double tilt = Math.abs(heading().y) * 0.5 * bodyLength();
        return outline().inflate(fins, fins + tilt, fins);
    }

    /** Lines its parts up from tail to snout. They are as wide as the body there, and the tail tapers. */
    private void placeParts()
    {
        int count = getParts().length;
        double width = lengthInBlocks() * biology().bodyWidth();
        for (int i = 0; i < count; i++)
        {
            double along = (i + 0.5) / count - 0.5;
            double thickness = Mth.clamp(1.0 + 2.0 * (1.0 - TAIL) * (along + 0.1), TAIL, 1.0);
            Vec3 middle = position().add(0.0, 0.5 * getBbHeight(), 0.0).add(heading().scale(along * bodyLength()));
            getParts()[i].place(middle.add(0.0, -0.5 * thickness * getBbHeight(), 0.0), Math.max(thickness * width, bodyLength() / count * 0.75), thickness * getBbHeight());
        }
    }

    /**
     * Moves with the square box of its type. The long one grows into the bank when the animal turns, and a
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
        if (isMultipartEntity())
            placeParts();
        if (level().isClientSide())
        {
            if (this.blowTicks > 0 && biology().blow() != null)
            {
                showBlow(biology().blow());
                this.blowTicks--;
            }
            double moved = Math.sqrt(Mth.square(getX() - this.xo) + Mth.square(getY() - this.yo) + Mth.square(getZ() - this.zo));
            this.visibleSpeed += (float) (moved * TICKS_PER_SECOND / lengthInBlocks() - this.visibleSpeed) * SPEED_SMOOTHING;
        }
    }

    /** For a picture in the field guide, which is in no water and yet should not look stranded. */
    public void showInBook()
    {
        this.inBook = true;
    }

    /** Of a picture that shows this movement, whatever the animal would do by itself. */
    public void showMovement(String movement)
    {
        this.shownMovement = movement;
    }

    /** The movement it was told to show, or null if it chooses by itself. */
    @Nullable
    public String shownMovement()
    {
        return this.shownMovement;
    }

    /** The clip to draw it with. */
    public String shownAnimation()
    {
        return this.shownMovement == null ? currentAnimation() : animationPrefix() + this.shownMovement;
    }

    protected boolean isInBook()
    {
        return this.inBook;
    }

    public float visibleSpeed()
    {
        return this.visibleSpeed;
    }

    @Nullable
    @Override
    public String openMouthAnimation()
    {
        // The beak of an octopus is out of sight below its arms.
        return (biology().hunting() != null || breathesAir() || biology().sieves()) && biology().body() != BodyPlan.OCTOPUS ? animationPrefix() + "gape" : null;
    }

    /** How far it is in its movements, in ticks. Only the differences count. */
    public double animationTicks(float partialTick)
    {
        return this.tickCount + (double) partialTick;
    }

    /** Made when first drawn, because only by then a client knows it by the id the server gave it. */
    public Playback playback()
    {
        if (this.playback == null)
            this.playback = new Playback(getId());
        return this.playback;
    }

    // ---- sound: a small animal is quieter

    @Override
    protected float getSoundVolume()
    {
        return (float) Mth.clamp(lengthInBlocks(), 0.1, 1.0);
    }
}
