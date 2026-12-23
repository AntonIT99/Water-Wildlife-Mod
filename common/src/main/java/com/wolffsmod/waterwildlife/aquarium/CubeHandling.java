package com.wolffsmod.waterwildlife.aquarium;

import com.wolffsmod.waterwildlife.registry.WildSpecies;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.BucketItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.MobBucketItem;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;

/** What players do with a small aquarium. */
final class CubeHandling extends Handling
{
    /** Longest fish that has room to turn in it, in cm. */
    static final double LONGEST_FISH = 8.0;

    CubeHandling(BlockState state, Level level, BlockPos pos, Player player, InteractionHand hand)
    {
        super(state, level, pos, player, hand);
    }

    @Override
    @Nullable
    FurnishedEntity bottom()
    {
        return cube();
    }

    @Nullable
    private CubeEntity cube()
    {
        return this.level.getBlockEntity(this.pos) instanceof CubeEntity cube ? cube : null;
    }

    InteractionResult touch()
    {
        CubeEntity cube = cube();
        if (cube == null)
            return InteractionResult.PASS;
        if (this.stack.isEmpty())
            return this.hand == InteractionHand.MAIN_HAND ? withEmptyHand() : InteractionResult.PASS;
        if (this.stack.is(Items.WATER_BUCKET))
            return withWater(cube);
        if (this.stack.is(Items.BUCKET))
            return withBucket(cube);
        if (this.stack.getItem() instanceof MobBucketItem)
            return withFish(cube);
        BlockState content = content();
        return content == null ? InteractionResult.PASS : withContent(content);
    }

    private InteractionResult withEmptyHand()
    {
        if (this.player.isShiftKeyDown())
            return takeContent();
        if (!this.level.isClientSide())
            this.level.setBlock(this.pos, this.state.cycle(CubeBlock.LIT), Block.UPDATE_ALL);
        sound(SoundEvents.LEVER_CLICK);
        return done();
    }

    private InteractionResult withWater(CubeEntity cube)
    {
        if (cube.isFilled())
        {
            if (!this.level.isClientSide() && !cube.fish().isEmpty())
            {
                ItemStack fish = cube.fish();
                cube.setFish(ItemStack.EMPTY);
                exchange(fish);
                soundForAll(SoundEvents.BUCKET_FILL_FISH);
            }
            return InteractionResult.CONSUME;
        }
        if (evaporates())
            return done();
        if (!this.level.isClientSide())
            cube.setFilled(true);
        exchange(new ItemStack(Items.BUCKET));
        sound(SoundEvents.BUCKET_EMPTY);
        return done();
    }

    private InteractionResult withBucket(CubeEntity cube)
    {
        if (!cube.isFilled())
            return InteractionResult.PASS;
        if (this.level.isClientSide())
            return InteractionResult.CONSUME;
        if (!cube.fish().isEmpty())
        {
            tell("inhabited");
            return InteractionResult.CONSUME;
        }
        cube.setFilled(false);
        exchange(new ItemStack(Items.WATER_BUCKET));
        soundForAll(SoundEvents.BUCKET_FILL);
        return InteractionResult.CONSUME;
    }

    private InteractionResult withFish(CubeEntity cube)
    {
        if (!cube.isFilled() && evaporates())
            return done();
        if (this.level.isClientSide())
            return InteractionResult.CONSUME;
        WildSpecies species = CubeEntity.species(this.stack);
        if (!cube.fish().isEmpty())
            tell("small.taken");
        else if (species == null || CubeEntity.length(species, this.stack) > LONGEST_FISH + 0.5)
            tell("small.too_long");
        else
        {
            cube.setFilled(true);
            cube.setFish(this.stack.copyWithCount(1));
            this.player.setItemInHand(this.hand, BucketItem.getEmptySuccessItem(this.stack, this.player));
            soundForAll(SoundEvents.BUCKET_EMPTY_FISH);
        }
        return InteractionResult.CONSUME;
    }
}
