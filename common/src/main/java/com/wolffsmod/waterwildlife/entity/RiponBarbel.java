package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ripon barbel, Ripon-Barbe, barbeau de Ripon. The great barb of Lake Victoria and its rivers. */
public class RiponBarbel extends WildFish
{
    public RiponBarbel(EntityType<? extends RiponBarbel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RIPON_BARBEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ripon_barbel.";
    }
}
