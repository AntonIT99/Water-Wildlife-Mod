package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tinfoil Barb, Brassenbarbe, Barbeau de Schwanenfeld. */
public class TinfoilBarb extends WildFish
{
    public TinfoilBarb(EntityType<? extends TinfoilBarb> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TINFOIL_BARB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tinfoil_barb.";
    }
}
