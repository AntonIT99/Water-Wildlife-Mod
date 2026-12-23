package com.wolffsmod.waterwildlife.aquarium;

import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.platform.StackData;
import com.wolffsmod.waterwildlife.platform.StackFormat;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeBlocks;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import org.jetbrains.annotations.Nullable;

import net.minecraft.ChatFormatting;
import net.minecraft.core.BlockPos;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.state.BlockState;

import java.util.List;

/**
 * What is in a small aquarium: water, ground, decoration and one little fish. The fish is kept as it is in a bucket, so time stands
 * still for it, and it costs the server nothing.
 */
public class CubeEntity extends FurnishedEntity
{
    private static final String WATER_TAG = "Water";
    private static final String LIT_TAG = "Lit";
    private static final String FISH_TAG = "Fish";
    /** For the text of the item, which cannot read the fish itself. */
    private static final String SPECIES_TAG = "Species";
    private static final String LENGTH_TAG = "Length";

    private boolean filled;
    private boolean wasLit;
    private ItemStack fish = ItemStack.EMPTY;

    public CubeEntity(BlockPos pos, BlockState state)
    {
        super(WildlifeBlocks.SMALL_AQUARIUM.get(), pos, state);
    }

    public boolean isFilled()
    {
        return this.filled;
    }

    void setFilled(boolean isFilled)
    {
        this.filled = isFilled;
        changed();
    }

    /** The bucket out of which the fish came, or nothing. */
    public ItemStack fish()
    {
        return this.fish;
    }

    void setFish(ItemStack bucket)
    {
        this.fish = bucket;
        changed();
    }

    /** Whether it was lit when it was picked up. */
    boolean wasLit()
    {
        return this.wasLit;
    }

    private boolean isPlain()
    {
        return !this.filled && this.fish.isEmpty() && ground().isAir() && decoration().isAir();
    }

    /** The item for this block with everything in it. An empty one stays an ordinary item, so that it stacks. */
    ItemStack packed(BlockState state)
    {
        ItemStack stack = new ItemStack(state.getBlock());
        if (!isPlain())
            saveTo(stack);
        return stack;
    }

    /** The species whose living fish is in a bucket, or null for the animals of others. */
    @Nullable
    public static WildSpecies species(ItemStack bucket)
    {
        return WildlifeEntities.species().stream().filter(species -> bucket.is(WildlifeItems.bucket(species))).findFirst().orElse(null);
    }

    static double length(WildSpecies species, ItemStack bucket)
    {
        double length = StackData.bucketData(bucket).getDouble(FishStacks.BUCKET_LENGTH);
        return length > 0.0 ? length : species.biology().typicalLength();
    }

    public static void describe(ItemStack stack, List<Component> lines)
    {
        CompoundTag tag = StackData.blockData(stack);
        WildlifeEntities.species().stream().filter(species -> species.id().equals(tag.getString(SPECIES_TAG))).findFirst().ifPresent(species ->
        {
            lines.add(species.type().get().getDescription().copy().withStyle(ChatFormatting.GRAY));
            lines.add(FishStacks.size(species.biology(), (int) Math.round(tag.getDouble(LENGTH_TAG))).withStyle(ChatFormatting.GRAY));
        });
    }

    @Override
    protected void write(CompoundTag tag, StackFormat format)
    {
        super.write(tag, format);
        tag.putBoolean(WATER_TAG, this.filled);
        tag.putBoolean(LIT_TAG, getBlockState().getValue(CubeBlock.LIT));
        WildSpecies species = species(this.fish);
        if (species == null)
            return;
        tag.put(FISH_TAG, format.write(this.fish));
        tag.putString(SPECIES_TAG, species.id());
        tag.putDouble(LENGTH_TAG, length(species, this.fish));
    }

    @Override
    protected void read(CompoundTag tag, StackFormat format)
    {
        super.read(tag, format);
        this.filled = tag.getBoolean(WATER_TAG);
        this.wasLit = tag.getBoolean(LIT_TAG);
        this.fish = tag.contains(FISH_TAG) ? format.read(tag.getCompound(FISH_TAG)) : ItemStack.EMPTY;
    }
}
