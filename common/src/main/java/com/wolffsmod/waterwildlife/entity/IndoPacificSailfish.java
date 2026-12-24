package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Indo-Pacific sailfish, Pazifischer Fächerfisch, voilier de l'Indo-Pacifique. A spear and a huge blue sail. */
public class IndoPacificSailfish extends WildFish
{
    public IndoPacificSailfish(EntityType<? extends IndoPacificSailfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.INDO_PACIFIC_SAILFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.indo_pacific_sailfish.";
    }
}
