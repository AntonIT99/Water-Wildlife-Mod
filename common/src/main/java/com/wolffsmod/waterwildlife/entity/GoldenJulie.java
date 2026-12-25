package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Golden julie, Gelber Schlankcichlide, julie dorée. Never far from its crevice in the rocks. */
public class GoldenJulie extends WildFish
{
    public GoldenJulie(EntityType<? extends GoldenJulie> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOLDEN_JULIE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.golden_julie.";
    }
}
