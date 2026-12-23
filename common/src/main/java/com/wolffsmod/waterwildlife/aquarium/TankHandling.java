package com.wolffsmod.waterwildlife.aquarium;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.guide.TankReport;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.sounds.SoundSource;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.Pose;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.BucketItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.MobBucketItem;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.Vec3;

import java.util.Comparator;

/** What players do with an aquarium that fills whole blocks. */
final class TankHandling extends Handling
{
    /** How many blocks beside a hatch at its own height, above and below it someone may come out. */
    private static final int[] WAYS_OUT = {0, 1, -1, -2};

    private final Vec3 where;
    private final Direction face;

    TankHandling(BlockState state, Level level, BlockPos pos, Player player, InteractionHand hand, BlockHitResult hit)
    {
        super(state, level, pos, player, hand);
        this.where = hit.getLocation();
        this.face = hit.getDirection();
    }

    @Override
    @Nullable
    FurnishedEntity bottom()
    {
        return entity(Aquariums.floorAt(this.level, this.pos, this.where, this.player));
    }

    InteractionResult touch()
    {
        if (this.stack.isEmpty())
            return this.hand == InteractionHand.MAIN_HAND ? withEmptyHand() : InteractionResult.PASS;
        if (this.stack.is(Items.WATER_BUCKET))
            return withWater();
        if (this.stack.is(Items.BUCKET))
            return withBucket();
        if (this.stack.getItem() instanceof MobBucketItem bucket)
            return withAnimal(bucket);
        if (this.stack.is(WildlifeItems.AQUARIUM_HATCH.get()))
            return withHatch();
        BlockState content = content();
        if (content != null)
            return withContent(content);
        return AquariumEntity.isFood(this.stack) ? withFood() : InteractionResult.PASS;
    }

    @Nullable
    private AquariumEntity entity(BlockPos at)
    {
        return this.level.getBlockEntity(at) instanceof AquariumEntity entity ? entity : null;
    }

    private boolean isFilled()
    {
        return this.state.getValue(AquariumBlock.FILLED);
    }

    // ---- hands

    private InteractionResult withEmptyHand()
    {
        AquariumEntity here = entity(this.pos);
        Direction pane = Aquariums.paneAt(this.state, this.face, this.pos, this.where);
        boolean isHatch = here != null && here.hatch() != null && here.hatch() == pane;
        if (this.player.isShiftKeyDown())
            return isHatch ? takeHatch(here) : takeContent();
        if (isHatch)
            return passThrough(pane);
        if (this.player instanceof ServerPlayer viewer)
            AquariumMenu.open(viewer, this.pos);
        return done();
    }

    private InteractionResult takeHatch(AquariumEntity here)
    {
        if (!this.level.isClientSide())
        {
            here.setHatch(null);
            give(new ItemStack(WildlifeItems.AQUARIUM_HATCH.get()));
        }
        sound(SoundEvents.GLASS_HIT);
        return done();
    }

    // ---- water and animals

    private InteractionResult withWater()
    {
        if (isFilled())
        {
            WildAnimal fish = this.player instanceof ServerPlayer catcher ? TankReport.lookedAt(catcher) : null;
            if (fish != null)
                fish.interact(this.player, this.hand);
            // Never passed on, or the water would be poured over the floor of the room.
            return InteractionResult.CONSUME;
        }
        if (evaporates())
            return done();
        if (!this.level.isClientSide())
            Aquariums.set(this.level, this.pos, AquariumBlock.FILLED, true);
        exchange(new ItemStack(Items.BUCKET));
        sound(SoundEvents.BUCKET_EMPTY);
        return done();
    }

    private InteractionResult withBucket()
    {
        if (!isFilled())
            return InteractionResult.PASS;
        if (this.level.isClientSide())
            return InteractionResult.CONSUME;
        if (!Aquariums.animals(this.level, Aquariums.blocks(this.level, this.pos)).isEmpty())
        {
            tell("inhabited");
            return InteractionResult.CONSUME;
        }
        Aquariums.set(this.level, this.pos, AquariumBlock.FILLED, false);
        exchange(new ItemStack(Items.WATER_BUCKET));
        soundForAll(SoundEvents.BUCKET_FILL);
        return InteractionResult.CONSUME;
    }

    private InteractionResult withAnimal(MobBucketItem bucket)
    {
        if (!isFilled() && evaporates())
            return done();
        if (!this.level.isClientSide())
        {
            if (!isFilled())
                Aquariums.set(this.level, this.pos, AquariumBlock.FILLED, true);
            bucket.checkExtraContent(this.player, this.level, this.stack, this.pos);
            this.level.getEntitiesOfClass(WildAnimal.class, new AABB(this.pos).inflate(1.0), fish -> fish.tickCount == 0).stream()
                .min(Comparator.comparingDouble(fish -> fish.distanceToSqr(Vec3.atCenterOf(this.pos)))).map(TankReport::whatItLacks).ifPresent(lack -> this.player.displayClientMessage(lack, true));
        }
        this.player.setItemInHand(this.hand, BucketItem.getEmptySuccessItem(this.stack, this.player));
        sound(SoundEvents.BUCKET_EMPTY_FISH);
        return done();
    }

    // ---- what is put into it

    private InteractionResult withFood()
    {
        if (this.level.isClientSide())
            return InteractionResult.SUCCESS;
        AquariumEntity feeder = AquariumMenu.feeder(this.level, this.pos);
        if (feeder == null)
            return InteractionResult.PASS;
        ItemStack there = feeder.food();
        if (there.isEmpty())
            feeder.setItem(0, this.player.getAbilities().instabuild ? this.stack.copy() : this.stack.split(this.stack.getCount()));
        else if (ItemStack.matches(there.copyWithCount(1), this.stack.copyWithCount(1)))
        {
            int moved = Math.min(this.stack.getCount(), there.getMaxStackSize() - there.getCount());
            there.grow(moved);
            feeder.setChanged();
            if (!this.player.getAbilities().instabuild)
                this.stack.shrink(moved);
        }
        else
        {
            tell("other_food");
            return InteractionResult.CONSUME;
        }
        tell("fed");
        this.level.playSound(null, this.pos, SoundEvents.ITEM_FRAME_ADD_ITEM, SoundSource.BLOCKS, 0.7F, 1.0F);
        return InteractionResult.SUCCESS;
    }

    // ---- hatch

    private InteractionResult withHatch()
    {
        AquariumEntity here = entity(this.pos);
        Direction pane = Aquariums.paneAt(this.state, this.face, this.pos, this.where);
        if (here == null || pane == null || here.hatch() != null)
            return InteractionResult.CONSUME;
        if (!Aquariums.isRoomy(this.level, this.pos))
        {
            tell("too_small_for_hatch");
            return InteractionResult.CONSUME;
        }
        if (!this.level.isClientSide())
        {
            here.setHatch(pane);
            useUpOne();
        }
        sound(SoundEvents.GLASS_PLACE);
        return done();
    }

    private InteractionResult passThrough(Direction side)
    {
        if (!(this.player instanceof ServerPlayer swimmer) || swimmer.isPassenger())
            return InteractionResult.CONSUME;
        boolean isInside = this.level.getBlockState(BlockPos.containing(swimmer.getEyePosition())).getBlock() instanceof AquariumBlock;
        Vec3 beyond = isInside ? wayOut(swimmer, side) : wayIn(swimmer);
        if (beyond == null)
        {
            tell("no_room");
            return InteractionResult.CONSUME;
        }
        swimmer.teleportTo(beyond.x, beyond.y, beyond.z);
        swimmer.resetFallDistance();
        this.level.playSound(null, this.pos, isInside ? SoundEvents.AMBIENT_UNDERWATER_EXIT : SoundEvents.AMBIENT_UNDERWATER_ENTER, SoundSource.PLAYERS, 0.6F, 1.0F);
        return InteractionResult.CONSUME;
    }

    @Nullable
    private Vec3 wayIn(ServerPlayer swimmer)
    {
        // Either this block is the lower of two, or the one below it is.
        for (int down = 0; down < 2; down++)
        {
            Vec3 place = Vec3.atBottomCenterOf(this.pos.below(down)).add(0.0, AquariumBlock.GROUND / 16.0, 0.0);
            if (fits(swimmer, place) && this.level.getBlockState(BlockPos.containing(place)).getBlock() instanceof AquariumBlock)
                return place;
        }
        return null;
    }

    @Nullable
    private Vec3 wayOut(ServerPlayer swimmer, Direction side)
    {
        BlockPos beside = side == Direction.DOWN ? this.pos.below(2) : this.pos.relative(side);
        for (int up : WAYS_OUT)
        {
            Vec3 place = Vec3.atBottomCenterOf(beside.above(up));
            if ((side != Direction.DOWN || up <= 0) && fits(swimmer, place))
                return place;
        }
        return null;
    }

    private boolean fits(ServerPlayer swimmer, Vec3 place)
    {
        AABB body = swimmer.getDimensions(Pose.STANDING).makeBoundingBox(place);
        return this.level.noCollision(swimmer, body.deflate(1.0E-3));
    }
}
