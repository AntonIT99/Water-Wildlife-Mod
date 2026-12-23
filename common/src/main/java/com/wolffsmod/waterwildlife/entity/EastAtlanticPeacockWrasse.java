package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** East Atlantic peacock wrasse, Pfauenlippfisch, crénilabre paon. Males build a nest of seaweed. */
public class EastAtlanticPeacockWrasse extends WildFish
{
    public EastAtlanticPeacockWrasse(EntityType<? extends EastAtlanticPeacockWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EAST_ATLANTIC_PEACOCK_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.east_atlantic_peacock_wrasse.";
    }
}
