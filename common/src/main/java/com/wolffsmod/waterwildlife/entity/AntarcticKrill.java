package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Antarctic krill, Antarktischer Krill, krill antarctique. The swarms that feed the Southern Ocean. */
public class AntarcticKrill extends WildFish
{
    public AntarcticKrill(EntityType<? extends AntarcticKrill> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ANTARCTIC_KRILL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.antarctic_krill.";
    }
}
