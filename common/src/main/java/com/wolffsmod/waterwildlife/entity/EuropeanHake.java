package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European hake, Seehecht, merlu. Slate-grey hunter with a black mouth. */
public class EuropeanHake extends WildFish
{
    public EuropeanHake(EntityType<? extends EuropeanHake> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_HAKE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_hake.";
    }
}
