package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Silver arowana, Silber-Arowana, arowana argenté. Leaps from flooded forests to take insects from branches. */
public class SilverArowana extends WildFish
{
    public SilverArowana(EntityType<? extends SilverArowana> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SILVER_AROWANA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.silver_arowana.";
    }
}
