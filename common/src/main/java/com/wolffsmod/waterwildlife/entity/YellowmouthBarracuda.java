package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellowmouth barracuda, bécune à bouche jaune, the barracuda of the Mediterranean. Hunts in schools. */
public class YellowmouthBarracuda extends WildFish
{
    public YellowmouthBarracuda(EntityType<? extends YellowmouthBarracuda> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOWMOUTH_BARRACUDA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellowmouth_barracuda.";
    }
}
