package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sloane's viperfish, Viperfisch, chauliode de Sloane. Hangs in the dark and lures its prey. */
public class SloanesViperfish extends WildFish
{
    public SloanesViperfish(EntityType<? extends SloanesViperfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SLOANES_VIPERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sloanes_viperfish.";
    }
}
