package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Vundu, Vundu, vundu. The largest catfish of the Zambezi. */
public class Vundu extends WildFish
{
    public Vundu(EntityType<? extends Vundu> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.VUNDU;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.vundu.";
    }
}
