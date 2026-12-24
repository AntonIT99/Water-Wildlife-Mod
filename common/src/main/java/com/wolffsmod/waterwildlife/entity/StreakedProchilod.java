package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Streaked prochilod, Gestreifter Barbensalmler, prochilode rayé. Sucks mud in great shoals from the Paraná to the Plata. */
public class StreakedProchilod extends WildFish
{
    public StreakedProchilod(EntityType<? extends StreakedProchilod> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.STREAKED_PROCHILOD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.streaked_prochilod.";
    }
}
