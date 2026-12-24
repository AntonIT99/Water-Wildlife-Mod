package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Noble crayfish, Edelkrebs, écrevisse à pattes rouges. Walks over the beds of clean rivers after dark and flicks its tail to get away backwards. */
public class NobleCrayfish extends WildFish
{
    public NobleCrayfish(EntityType<? extends NobleCrayfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NOBLE_CRAYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.noble_crayfish.";
    }
}
