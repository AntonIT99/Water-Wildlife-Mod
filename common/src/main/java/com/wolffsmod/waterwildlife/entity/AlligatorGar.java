package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Alligator gar, Alligatorhecht, lépisosté alligator. Armoured giant that hangs still in warm bayous and rivers. */
public class AlligatorGar extends WildFish
{
    public AlligatorGar(EntityType<? extends AlligatorGar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ALLIGATOR_GAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.alligator_gar.";
    }
}
