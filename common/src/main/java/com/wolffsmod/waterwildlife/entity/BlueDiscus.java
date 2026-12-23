package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blue discus, Blauer Diskus, discus bleu. A round disc that hides among sunken trees. */
public class BlueDiscus extends WildFish
{
    public BlueDiscus(EntityType<? extends BlueDiscus> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUE_DISCUS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blue_discus.";
    }
}
